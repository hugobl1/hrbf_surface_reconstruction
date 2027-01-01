import argparse
import logging
import os
import random
import sys
import time

import cupy as cp
import numpy as np
import optix as ox
import torch
from omegaconf import OmegaConf

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from classes import point_cloud, scene
from optix_raycasting import optix_utils as u_ox
from optix_raycasting import render_optix as r_ox
from utils import general_utils as utilities


log = logging.getLogger("check_backward_equivalence")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare two RenderOptix backward settings that should be mathematically equivalent."
    )
    parser.add_argument("-config", default="configs/bmvs.yml")
    parser.add_argument("--scene_path", default=None)
    parser.add_argument("--checkpoint", type=int, default=0)
    parser.add_argument("--checkpoint_folder", default="")
    parser.add_argument("--camera_index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--rtol", type=float, default=1e-4)
    return parser.parse_args()


def max_abs_and_rel(a, b):
    if a is None and b is None:
        return 0.0, 0.0
    if a is None or b is None:
        return float("inf"), float("inf")
    diff = (a - b).detach()
    max_abs = float(diff.abs().max().item()) if diff.numel() else 0.0
    denom = torch.maximum(a.detach().abs(), b.detach().abs()).clamp_min(1e-8)
    max_rel = float((diff.abs() / denom).max().item()) if diff.numel() else 0.0
    return max_abs, max_rel


def build_scene(config, args):
    if args.scene_path:
        config.scene.source_path = args.scene_path
    config.training.checkpoint = args.checkpoint
    if args.checkpoint_folder:
        config.training.checkpoint_folder = args.checkpoint_folder
    if args.checkpoint > 0 and config.pointcloud.init_method == "ply":
        config.pointcloud.ply.init_solver = "random"

    pc = point_cloud.PointCloud(data_type=config.pointcloud.data_type, device=device)
    sc = scene.Scene(
        config=config,
        pointcloud=pc,
        train_resolution_radii=config.scene.train_resolution_radii,
        test_resolution_radii=config.scene.test_resolution_radii,
    )
    if args.checkpoint > 0:
        pc.restore_model(args.checkpoint, config.training.checkpoint_folder, config.training.optimization)
    return pc, sc


def build_optix(pc):
    ctx = u_ox.create_context(log=log)
    pipeline_options = ox.PipelineCompileOptions(
        traversable_graph_flags=ox.TraversableGraphFlags.ALLOW_SINGLE_GAS,
        num_payload_values=1,
        num_attribute_values=0,
        exception_flags=ox.ExceptionFlags.NONE,
        pipeline_launch_params_variable_name="params",
    )
    module_fwd = u_ox.create_module(ctx, pipeline_options, stage="forward", radiance_mode=pc.radiance_mode)
    program_grps_fwd = u_ox.create_program_groups(ctx, module_fwd)
    pipeline_fwd = u_ox.create_pipeline(ctx, program_grps_fwd, pipeline_options)
    module_bwd = u_ox.create_module(ctx, pipeline_options, stage="backward", radiance_mode=pc.radiance_mode)
    program_grps_bwd = u_ox.create_program_groups(ctx, module_bwd)
    pipeline_bwd = u_ox.create_pipeline(ctx, program_grps_bwd, pipeline_options)

    cp_positions, cp_radii, cp_normals = utilities.torch2cupy(pc.positions, pc.get_scale(), pc.normals)
    bboxes = u_ox.compute_spheres_bbox(cp_positions, cp_radii)
    gas = u_ox.create_acceleration_structure(ctx, bboxes)
    frozen_positions = cp_positions.copy()
    frozen_radii = cp_radii.copy()
    frozen_normals = cp_normals.copy()
    frozen_sbt_fwd = u_ox.create_sbt(program_grps_fwd, frozen_positions, frozen_radii, frozen_normals)
    frozen_sbt_bwd = u_ox.create_sbt(program_grps_bwd, frozen_positions, frozen_radii, frozen_normals)
    return (
        ctx,
        program_grps_fwd,
        pipeline_fwd,
        program_grps_bwd,
        pipeline_bwd,
        gas,
        frozen_positions,
        frozen_radii,
        frozen_normals,
        bboxes[:, :3].min(axis=0),
        bboxes[:, 3:].max(axis=0),
        frozen_sbt_fwd,
        frozen_sbt_bwd,
    )


def clone_inputs(config, pc):
    positions, factor_a, radii, factor_b, normals, color_features, sph_gauss_features, bandwidth_sharpness, lobe_axis = pc.get_data(
        normalized_lobe_axis=not config.training.normalize_lobe_axis
    )
    tensors = [
        positions,
        radii,
        factor_b,
        normals,
        factor_a,
        color_features,
        sph_gauss_features,
        bandwidth_sharpness,
        lobe_axis,
        pc.get_global_scale(),
    ]
    cloned = []
    for tensor in tensors:
        out = tensor.detach().clone().requires_grad_(tensor.requires_grad)
        cloned.append(out)
    return cloned


def run_once(config, pc, camera, optix_bundle, hit_prim_idx, use_transmittance_grad, use_entropy_grad, atomic_grad_mask=0x7f):
    (
        ctx,
        program_grps_fwd,
        pipeline_fwd,
        program_grps_bwd,
        pipeline_bwd,
        gas,
        _frozen_positions,
        _frozen_radii,
        _frozen_normals,
        frozen_bbox_min,
        frozen_bbox_max,
        frozen_sbt_fwd,
        frozen_sbt_bwd,
    ) = optix_bundle
    positions, radii, factor_b, normals, factor_a, color_features, sph_gauss_features, bandwidth_sharpness, lobe_axis, global_scale = clone_inputs(config, pc)
    settings = r_ox.RenderOptixSettings(
        ctx,
        False,
        gas,
        program_grps_fwd,
        pipeline_fwd,
        program_grps_bwd,
        pipeline_bwd,
        camera,
        config.training.max_prim_slice,
        pc.num_sph_gauss,
        iteration=0,
        jitter=config.training.jitter,
        rnd_sample=config.training.rnd_sample,
        supersampling=(config.training.supersampling_x, config.training.supersampling_y),
        white_background=config.scene.white_background,
        hit_prim_idx=hit_prim_idx,
        profile_timing=True,
        check_grad_anomaly=True,
        sync_launches=True,
        use_transmittance_grad=use_transmittance_grad,
        use_entropy_grad=use_entropy_grad,
        atomic_grad_mask=atomic_grad_mask,
    )
    settings.freeze_trace_geometry = True
    settings.frozen_bbox_min = frozen_bbox_min
    settings.frozen_bbox_max = frozen_bbox_max
    settings.frozen_sbt_fwd = frozen_sbt_fwd
    settings.frozen_sbt_bwd = frozen_sbt_bwd

    torch.cuda.synchronize()
    start = time.perf_counter()
    image, ray_transmittance, ray_entropy = r_ox.RenderOptixFunction.apply(
        positions,
        radii,
        factor_b,
        normals,
        factor_a,
        color_features,
        sph_gauss_features,
        bandwidth_sharpness,
        lobe_axis,
        global_scale,
        settings,
    )
    loss = image.square().mean()
    loss.backward()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    grads = {
        "positions": positions.grad,
        "radii": radii.grad,
        "factor_b": factor_b.grad,
        "normals": normals.grad,
        "factor_a": factor_a.grad,
        "color_features": color_features.grad,
        "global_scale": global_scale.grad,
    }
    return image.detach(), ray_transmittance.detach(), ray_entropy.detach(), grads, elapsed, dict(settings.dict_time)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this check.")

    config = OmegaConf.load(args.config)
    pc, sc = build_scene(config, args)
    camera = sc.getTrainCameras(config.scene.train_resolution_radii)[args.camera_index]
    optix_bundle = build_optix(pc)

    buffer_size = (
        camera.image_height
        * camera.image_width
        * config.training.supersampling_x
        * config.training.supersampling_y
        * config.training.max_prim_slice
    )
    hit_prim_idx = cp.zeros((buffer_size,), dtype=cp.int32)

    for trial in range(args.trials):
        ref = run_once(config, pc, camera, optix_bundle, hit_prim_idx, True, True)
        opt = run_once(config, pc, camera, optix_bundle, hit_prim_idx, False, False)
        image_ref, trans_ref, entropy_ref, grads_ref, time_ref, timing_ref = ref
        image_opt, trans_opt, entropy_opt, grads_opt, time_opt, timing_opt = opt

        print(f"trial {trial}")
        for name, a, b in [
            ("image", image_ref, image_opt),
            ("transmittance", trans_ref, trans_opt),
            ("entropy", entropy_ref, entropy_opt),
        ]:
            max_abs, max_rel = max_abs_and_rel(a, b)
            print(f"  {name}: max_abs={max_abs:.6g} max_rel={max_rel:.6g}")
            if not torch.allclose(a, b, atol=args.atol, rtol=args.rtol):
                raise RuntimeError(f"{name} mismatch")

        for name in sorted(grads_ref):
            max_abs, max_rel = max_abs_and_rel(grads_ref[name], grads_opt[name])
            print(f"  grad_{name}: max_abs={max_abs:.6g} max_rel={max_rel:.6g}")
            if not torch.allclose(grads_ref[name], grads_opt[name], atol=args.atol, rtol=args.rtol):
                raise RuntimeError(f"{name} gradient mismatch")

        print(
            "  time: "
            f"reference={time_ref:.4f}s optimized={time_opt:.4f}s "
            f"kernel_bwd_ref={timing_ref.get('time_to_backward', 0.0):.3f}ms "
            f"kernel_bwd_opt={timing_opt.get('time_to_backward', 0.0):.3f}ms"
        )


if __name__ == "__main__":
    main()
