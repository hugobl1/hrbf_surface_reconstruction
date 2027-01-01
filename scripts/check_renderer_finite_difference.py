import argparse
import sys
import logging
from types import SimpleNamespace

import cupy as cp
import numpy as np
import optix as ox
import torch
from omegaconf import OmegaConf

sys.path.append(".")

from classes import point_cloud, scene
from optix_raycasting import optix_utils as u_ox
from optix_raycasting import render_optix as r_ox
from utils import general_utils as utilities


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log = logging.getLogger(__name__)


def clone_leaf(tensor, requires_grad=True):
    return tensor.detach().clone().contiguous().requires_grad_(requires_grad)


def make_settings(config, camera, pointcloud, hit_prim_idx):
    ctx = u_ox.create_context(log=log)
    pipeline_options = ox.PipelineCompileOptions(
        traversable_graph_flags=ox.TraversableGraphFlags.ALLOW_SINGLE_GAS,
        num_payload_values=1,
        num_attribute_values=0,
        exception_flags=ox.ExceptionFlags.NONE,
        pipeline_launch_params_variable_name="params",
    )
    hard_support_3r = bool(
        getattr(config.training, "hard_gaussian_support_3r", True)
    )
    module_fwd = u_ox.create_module(
        ctx, pipeline_options, stage="forward", hard_support_3r=hard_support_3r,
        radiance_mode=pointcloud.radiance_mode,
    )
    program_grps_fwd = u_ox.create_program_groups(ctx, module_fwd)
    pipeline_fwd = u_ox.create_pipeline(ctx, program_grps_fwd, pipeline_options)
    module_bwd = u_ox.create_module(
        ctx, pipeline_options, stage="backward", hard_support_3r=hard_support_3r,
        radiance_mode=pointcloud.radiance_mode,
    )
    program_grps_bwd = u_ox.create_program_groups(ctx, module_bwd)
    pipeline_bwd = u_ox.create_pipeline(ctx, program_grps_bwd, pipeline_options)
    with torch.no_grad():
        cp_positions, cp_radii, cp_normals = utilities.torch2cupy(
            pointcloud.positions,
            pointcloud.get_scale(),
            pointcloud.normals,
        )
    frozen_positions = cp_positions.copy()
    frozen_radii = cp_radii.copy()
    frozen_normals = cp_normals.copy()
    bboxes = u_ox.compute_spheres_bbox(cp_positions, cp_radii)
    gas = u_ox.create_acceleration_structure(ctx, bboxes)
    frozen_sbt_fwd = u_ox.create_sbt(program_grps_fwd, frozen_positions, frozen_radii, frozen_normals)
    frozen_sbt_bwd = u_ox.create_sbt(program_grps_bwd, frozen_positions, frozen_radii, frozen_normals)

    return SimpleNamespace(
        ctx=ctx,
        gas=gas,
        frozen_positions=frozen_positions,
        frozen_radii=frozen_radii,
        frozen_normals=frozen_normals,
        frozen_sbt_fwd=frozen_sbt_fwd,
        frozen_sbt_bwd=frozen_sbt_bwd,
        frozen_bbox_min=bboxes[:, :3].min(axis=0),
        frozen_bbox_max=bboxes[:, 3:].max(axis=0),
        module_fwd=module_fwd,
        module_bwd=module_bwd,
        program_grps_fwd=program_grps_fwd,
        pipeline_fwd=pipeline_fwd,
        program_grps_bwd=program_grps_bwd,
        pipeline_bwd=pipeline_bwd,
        camera=camera,
        max_prim_slice=config.training.max_prim_slice,
        num_sph_gauss=pointcloud.num_sph_gauss,
        supersampling=(config.training.supersampling_x, config.training.supersampling_y),
        hit_prim_idx=hit_prim_idx,
    )


def render_loss(settings_bundle, tensors, include_transmittance=True, include_entropy=True, loss_mode="combined"):
    if getattr(settings_bundle, "verbose", False):
        print("render_loss:start", flush=True)
    if getattr(settings_bundle, "reset_hit_buffer", False):
        settings_bundle.hit_prim_idx.fill(-1)
    settings = r_ox.RenderOptixSettings(
        settings_bundle.ctx,
        False,
        settings_bundle.gas,
        settings_bundle.program_grps_fwd,
        settings_bundle.pipeline_fwd,
        settings_bundle.program_grps_bwd,
        settings_bundle.pipeline_bwd,
        settings_bundle.camera,
        settings_bundle.max_prim_slice,
        settings_bundle.num_sph_gauss,
        iteration=0,
        jitter=0,
        rnd_sample=0,
        supersampling=settings_bundle.supersampling,
        white_background=False,
        hit_prim_idx=settings_bundle.hit_prim_idx,
    )
    settings.debug_forward = getattr(settings_bundle, "verbose", False)
    settings.freeze_trace_geometry = getattr(settings_bundle, "freeze_trace_geometry", False)
    if settings.freeze_trace_geometry:
        settings.frozen_sbt_fwd = settings_bundle.frozen_sbt_fwd
        settings.frozen_sbt_bwd = settings_bundle.frozen_sbt_bwd
        settings.frozen_bbox_min = settings_bundle.frozen_bbox_min
        settings.frozen_bbox_max = settings_bundle.frozen_bbox_max
    image, transmittance, entropy = r_ox.RenderOptixFunction.apply(
        tensors["positions"],
        tensors["radii"],
        tensors["factor_b"],
        tensors["normals"],
        tensors["factor_a"],
        tensors["color_features"],
        tensors["sph_gauss_features"],
        tensors["bandwidth_sharpness"],
        tensors["lobe_axis"],
        tensors["global_scale"],
        settings,
    )
    if getattr(settings_bundle, "verbose", False):
        print("render_loss:after_render", flush=True)
    image_loss = image.square().mean() + 0.25 * image.mean()
    transmittance_loss = transmittance.square().mean()
    entropy_loss = entropy.mean()
    if loss_mode == "image":
        loss = image_loss
    elif loss_mode == "image_mean":
        loss = image.mean()
    elif loss_mode == "transmittance":
        loss = transmittance_loss
    elif loss_mode == "transmittance_mean":
        loss = transmittance.mean()
    elif loss_mode == "entropy":
        loss = entropy_loss
    else:
        loss = image_loss
        if include_transmittance:
            loss = loss + 0.1 * transmittance_loss
        if include_entropy:
            loss = loss + 1e-4 * entropy_loss
    return loss * getattr(settings_bundle, "loss_scale", 1.0)


def pick_index(grad, min_abs_grad):
    flat = grad.detach().abs().reshape(-1)
    value, flat_idx = torch.max(flat, dim=0)
    if float(value) < min_abs_grad:
        return None, float(value)
    return int(flat_idx), float(value)


def pick_top_indices(grad, min_abs_grad, top_k):
    flat = grad.detach().abs().reshape(-1)
    if top_k <= 0:
        return []
    top_k = min(top_k, flat.numel())
    values, indices = torch.topk(flat, top_k)
    out = []
    for value, index in zip(values.tolist(), indices.tolist()):
        if value >= min_abs_grad:
            out.append((int(index), float(value)))
    return out


def parse_eps_values(value):
    return [float(item) for item in value.split(",") if item]


def unravel(shape, flat_idx):
    idx = []
    for size in reversed(shape):
        idx.append(flat_idx % size)
        flat_idx //= size
    return tuple(reversed(idx))


def finite_difference(settings_bundle, base_tensors, name, index, eps, include_transmittance, include_entropy, loss_mode):
    plus = {key: value.detach().clone().contiguous() for key, value in base_tensors.items()}
    minus = {key: value.detach().clone().contiguous() for key, value in base_tensors.items()}
    plus[name].reshape(-1)[index] += eps
    minus[name].reshape(-1)[index] -= eps

    with torch.no_grad():
        loss_plus = render_loss(settings_bundle, plus, include_transmittance, include_entropy, loss_mode)
        loss_minus = render_loss(settings_bundle, minus, include_transmittance, include_entropy, loss_mode)
    return float((loss_plus - loss_minus) / (2.0 * eps))


def loss_value(settings_bundle, base_tensors, name, index, delta, include_transmittance, include_entropy, loss_mode):
    tensors = {key: value.detach().clone().contiguous() for key, value in base_tensors.items()}
    tensors[name].reshape(-1)[index] += delta
    with torch.no_grad():
        loss = render_loss(settings_bundle, tensors, include_transmittance, include_entropy, loss_mode)
    count = int(cp.count_nonzero(settings_bundle.hit_prim_idx == index).get())
    return float(loss), count


def inspect_indices(settings_bundle, tensors, indices, eps_values, include_transmittance, include_entropy, loss_mode):
    grad = tensors["radii"].grad.reshape(-1)
    radii = tensors["radii"].detach().reshape(-1)
    positions = tensors["positions"].detach().reshape(-1, 3)
    factor_a = tensors["factor_a"].detach().reshape(-1)
    factor_b = tensors["factor_b"].detach().reshape(-1)
    normals = tensors["normals"].detach().reshape(-1, 3)

    print("inspect_radii")
    print("index\tradius\tpos_norm\tfactor_a\tfactor_b\tnormal_norm\tanalytic\teps\tloss_minus\tloss_base\tloss_plus\tnumeric\tcount_minus\tcount_base\tcount_plus")
    for index in indices:
        base_loss, base_count = loss_value(settings_bundle, tensors, "radii", index, 0.0, include_transmittance, include_entropy, loss_mode)
        analytic = float(grad[index])
        radius = float(radii[index])
        pos_norm = float(torch.linalg.norm(positions[index]))
        fa = float(factor_a[index])
        fb = float(factor_b[index])
        normal_norm = float(torch.linalg.norm(normals[index]))
        for eps in eps_values:
            loss_plus, count_plus = loss_value(settings_bundle, tensors, "radii", index, eps, include_transmittance, include_entropy, loss_mode)
            loss_minus, count_minus = loss_value(settings_bundle, tensors, "radii", index, -eps, include_transmittance, include_entropy, loss_mode)
            numeric = (loss_plus - loss_minus) / (2.0 * eps)
            print(
                f"{index}\t{radius:.8g}\t{pos_norm:.8g}\t{fa:.8g}\t{fb:.8g}\t{normal_norm:.8g}\t"
                f"{analytic:.8g}\t{eps:.8g}\t{loss_minus:.9g}\t{base_loss:.9g}\t{loss_plus:.9g}\t"
                f"{numeric:.8g}\t{count_minus}\t{base_count}\t{count_plus}"
            )


def inspect_param_indices(settings_bundle, tensors, name, indices, eps_values, include_transmittance, include_entropy, loss_mode):
    grad = tensors[name].grad.reshape(-1)

    print(f"inspect_{name}")
    print("index\tanalytic\teps\tloss_minus\tloss_base\tloss_plus\tnumeric")
    for index in indices:
        base_loss, _ = loss_value(settings_bundle, tensors, name, index, 0.0, include_transmittance, include_entropy, loss_mode)
        analytic = float(grad[index])
        for eps in eps_values:
            loss_plus, _ = loss_value(settings_bundle, tensors, name, index, eps, include_transmittance, include_entropy, loss_mode)
            loss_minus, _ = loss_value(settings_bundle, tensors, name, index, -eps, include_transmittance, include_entropy, loss_mode)
            numeric = (loss_plus - loss_minus) / (2.0 * eps)
            print(f"{index}\t{analytic:.8g}\t{eps:.8g}\t{loss_minus:.9g}\t{base_loss:.9g}\t{loss_plus:.9g}\t{numeric:.8g}")


def main():
    parser = argparse.ArgumentParser(description="Finite-difference check for RenderOptixFunction gradients.")
    parser.add_argument("--config", default="configs/bmvs.yml")
    parser.add_argument("--scene", default="dataset/bmvs/bear")
    parser.add_argument("--camera_index", type=int, default=0)
    parser.add_argument("--eps", type=float, default=1e-4)
    parser.add_argument("--min_abs_grad", type=float, default=1e-7)
    parser.add_argument("--max_relative_error", type=float, default=0.2)
    parser.add_argument("--no_transmittance_loss", action="store_true")
    parser.add_argument("--no_entropy_loss", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--use_original_inputs", action="store_true")
    parser.add_argument("--focus_param", default=None)
    parser.add_argument("--top_k", type=int, default=1)
    parser.add_argument("--eps_values", default=None)
    parser.add_argument("--inspect_radii_indices", default=None)
    parser.add_argument("--inspect_param", default=None)
    parser.add_argument("--inspect_indices", default=None)
    parser.add_argument("--debug_max_gaussians_exceeded", action="store_true")
    parser.add_argument("--freeze_trace_geometry", action="store_true")
    parser.add_argument(
        "--soft_support",
        action="store_true",
        help="Disable the hard 3r Gaussian cutoff for conditional gradient checks.",
    )
    parser.add_argument("--loss_mode", choices=("combined", "image", "image_mean", "transmittance", "transmittance_mean", "entropy"), default="combined")
    parser.add_argument("--constant_color", type=float, default=None)
    parser.add_argument("--zero_factor_b", action="store_true")
    parser.add_argument("--set_factor_b", type=float, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--loss_scale", type=float, default=1.0)
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    config = OmegaConf.load(args.config)
    if args.soft_support:
        config.training.hard_gaussian_support_3r = False
    config.scene.source_path = args.scene
    config.training.jitter = 0
    config.training.rnd_sample = 0
    config.training.supersampling_x = 1
    config.training.supersampling_y = 1

    pc = point_cloud.PointCloud(data_type=config.pointcloud.data_type, device=device)
    sc = scene.Scene(
        config=config,
        pointcloud=pc,
        train_resolution_radii=config.scene.train_resolution_radii,
        test_resolution_radii=config.scene.test_resolution_radii,
    )
    pc.check_contiguous()
    camera = sc.getTrainCameras(config.scene.train_resolution_radii)[args.camera_index]
    with torch.no_grad():
        for cam in sc.getTrainCameras():
            dists_cam_gauss = torch.norm(pc.positions - cam.camera_center[None, :], dim=1)
            max_scale = torch.clamp(0.02 * dists_cam_gauss.flatten(), min=0.05, max=5.0)
            log_max_scale = torch.log(max_scale)
            pc.radii[pc.radii > log_max_scale] = log_max_scale[pc.radii > log_max_scale]
    buffer_size = camera.image_height * camera.image_width * config.training.max_prim_slice
    hit_prim_idx = cp.zeros((buffer_size,), dtype=cp.int32)
    settings_bundle = make_settings(config, camera, pc, hit_prim_idx)
    settings_bundle.verbose = args.verbose
    settings_bundle.reset_hit_buffer = False
    settings_bundle.freeze_trace_geometry = args.freeze_trace_geometry
    settings_bundle.loss_scale = args.loss_scale

    positions, factor_a, radii, factor_b, normals, color_features, sph_gauss_features, bandwidth_sharpness, lobe_axis = pc.get_data(
        normalized_lobe_axis=not config.training.normalize_lobe_axis
    )
    if args.use_original_inputs:
        tensors = {
            "positions": positions,
            "radii": radii,
            "factor_b": factor_b,
            "normals": normals,
            "factor_a": factor_a,
            "color_features": color_features,
            "sph_gauss_features": sph_gauss_features,
            "bandwidth_sharpness": bandwidth_sharpness,
            "lobe_axis": lobe_axis,
            "global_scale": pc.get_global_scale().reshape(()),
        }
        for tensor in tensors.values():
            if tensor.requires_grad:
                tensor.retain_grad()
    else:
        tensors = {
            "positions": clone_leaf(positions),
            "radii": clone_leaf(radii),
            "factor_b": clone_leaf(factor_b),
            "normals": clone_leaf(normals),
            "factor_a": clone_leaf(factor_a),
            "color_features": clone_leaf(color_features),
            "sph_gauss_features": clone_leaf(sph_gauss_features),
            "bandwidth_sharpness": clone_leaf(bandwidth_sharpness),
            "lobe_axis": clone_leaf(lobe_axis),
            "global_scale": clone_leaf(pc.get_global_scale().reshape(())),
        }
    if args.constant_color is not None:
        with torch.no_grad():
            tensors["color_features"].zero_()
            # forward_sh returns SH_RGB + 0.5, so set the DC coefficient to
            # produce the requested final RGB value after SH evaluation.
            tensors["color_features"][:, :, 0] = (args.constant_color - 0.5) / 0.28209479177387814
            tensors["sph_gauss_features"].zero_()
    if args.zero_factor_b:
        with torch.no_grad():
            tensors["factor_b"].zero_()
    if args.set_factor_b is not None:
        with torch.no_grad():
            tensors["factor_b"].fill_(args.set_factor_b)

    include_transmittance = not args.no_transmittance_loss
    include_entropy = not args.no_entropy_loss
    u_ox.launch_pipeline_forward.debug_max_gaussians_exceeded = args.debug_max_gaussians_exceeded
    loss = render_loss(settings_bundle, tensors, include_transmittance, include_entropy, args.loss_mode)
    print("initial_forward_ok", flush=True)
    loss.backward()
    torch.cuda.synchronize()
    print("initial_backward_ok", flush=True)

    checks = ["positions", "radii", "factor_a", "factor_b", "normals", "color_features", "global_scale"]
    if args.focus_param is not None:
        checks = [args.focus_param]
    eps_values = parse_eps_values(args.eps_values) if args.eps_values is not None else [args.eps]
    if args.inspect_radii_indices is not None:
        settings_bundle.reset_hit_buffer = True
        inspect_indices(
            settings_bundle,
            tensors,
            [int(item) for item in args.inspect_radii_indices.split(",") if item],
            eps_values,
            include_transmittance,
            include_entropy,
            args.loss_mode,
        )
        return
    if args.inspect_param is not None and args.inspect_indices is not None:
        settings_bundle.reset_hit_buffer = True
        inspect_param_indices(
            settings_bundle,
            tensors,
            args.inspect_param,
            [int(item) for item in args.inspect_indices.split(",") if item],
            eps_values,
            include_transmittance,
            include_entropy,
            args.loss_mode,
        )
        return
    rows = []
    failed = False
    for name in checks:
        grad = tensors[name].grad
        if grad is None:
            rows.append((name, "skip", "no_grad", "", "", ""))
            failed = True
            continue
        top_indices = pick_top_indices(grad, args.min_abs_grad, args.top_k)
        if not top_indices:
            _, grad_abs = pick_index(grad, 0.0)
            rows.append((name, "skip", "tiny_grad", grad_abs, "", ""))
            continue
        for flat_idx, _ in top_indices:
            analytic = float(grad.reshape(-1)[flat_idx])
            for eps in eps_values:
                numeric = finite_difference(settings_bundle, tensors, name, flat_idx, eps, include_transmittance, include_entropy, args.loss_mode)
                denom = max(abs(analytic), abs(numeric), 1e-8)
                rel_error = abs(analytic - numeric) / denom
                status = "ok" if rel_error <= args.max_relative_error else "fail"
                if status == "fail":
                    failed = True
                rows.append((name, status, unravel(tuple(tensors[name].shape), flat_idx), eps, analytic, numeric, rel_error))

    print(f"loss={float(loss.detach()):.9f}")
    print("name\tstatus\tindex\teps\tanalytic\tnumeric\trel_error")
    for row in rows:
        print("\t".join(str(item) for item in row))

    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
