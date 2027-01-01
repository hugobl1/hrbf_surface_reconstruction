import argparse
import json
import logging
import os

import cupy as cp
import mcubes
import numpy as np
import optix as ox
import torch
import trimesh
from omegaconf import OmegaConf
from torch.utils.dlpack import from_dlpack

from classes import point_cloud, scene
from optix_extract_implicit import optix_impl_utils as u_ox
from scripts.ply import write_ply
from utils import general_utils as utilities
from utils.logging_utils import configure_run_logging
from utils.run_config import RunConfigError, find_run_config, latest_checkpoint_iteration

log = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parser = argparse.ArgumentParser(description="Extract a mesh from an HRBF field.")
parser.add_argument("-output", type=str, default="output", help="Path to output folder")
parser.add_argument("-iter", type=int, default=-1, help="Test iteration")
parser.add_argument(
    "--initial_ply_config",
    type=str,
    default=None,
    help="Extract the mesh directly from the PLY initialization defined by this config instead of loading a checkpoint.",
)
parser.add_argument("-num_voxels", type=int, default=512, help="Number of voxels for the mesh")
parser.add_argument(
    "--block_voxels",
    type=int,
    default=0,
    help=(
        "Extract and polygonize the field in 3D blocks containing this many cells per axis. "
        "The value must be a multiple of 16 so Z blocks stay aligned with CUDA slabs. "
        "Zero keeps the original dense extraction."
    ),
)
parser.add_argument("--crop", action='store_true', help="Crop the mesh")
parser.add_argument("--center", action='store_true', help="Center the crop box")
parser.add_argument("--tandt", action='store_true', help="Use transforms.json to get the bounding box")
parser.add_argument(
    "--save_field_ply",
    action="store_true",
    help="Also save samples whose field differs from the background value (very large file).",
)
args = parser.parse_args()


if __name__ == "__main__":
    ############################################################################################################
    path_output = args.output
    initial_ply_mode = args.initial_ply_config is not None

    if initial_ply_mode:
        config_path = args.initial_ply_config
        if not os.path.isfile(config_path):
            parser.error(f"Initial PLY config not found: {config_path}")
        os.makedirs(path_output, exist_ok=True)
        test_iter = None
    else:
        # Check if output folder exists.
        if not os.path.exists(path_output):
            parser.error(f"Output folder not found: {path_output}")
        path_model = os.path.join(path_output, "models")
        test_iter = args.iter
        if test_iter == -1:
            try:
                test_iter = latest_checkpoint_iteration(path_model)
            except RunConfigError as exc:
                parser.error(str(exc))

        config_path = find_run_config(path_output)
    configure_run_logging(path_output)
    mesh_dir = os.path.join(path_output, "meshes")

    config=OmegaConf.load(config_path)
    if initial_ply_mode and config.pointcloud.init_method != "ply":
        parser.error(
            "--initial_ply_config requires pointcloud.init_method=ply "
            f"(found {config.pointcloud.init_method!r})"
        )
    test_point_cloud=point_cloud.PointCloud(data_type=config.pointcloud.data_type,device=device)
    tested_scene=scene.Scene(
        config=config,
        pointcloud=test_point_cloud,
        train_resolution_radii=config.scene.train_resolution_radii,
        test_resolution_radii=config.scene.test_resolution_radii,
        init_pc=initial_ply_mode,
    )
    if not initial_ply_mode:
        tested_scene.pointcloud.restore_model(test_iter,path_model,config.training.optimization)

    pointcloud = tested_scene.pointcloud
    with torch.no_grad():
        cp_positions, cp_radii, cp_factor_a, cp_beta_vec = utilities.torch2cupy(
            pointcloud.positions, pointcloud.get_scale(), pointcloud.get_factor_a(), pointcloud.get_beta()
        )
    bboxes = u_ox.compute_spheres_bbox(cp_positions, cp_radii)
    bb_min,bb_max=bboxes[:, :3], bboxes[:, 3:6]
    global_bb_min=cp.min(bb_min,axis=0)
    global_bb_max=cp.max(bb_max,axis=0)
    origin_tandt=cp.array([0.0,0.0,0.0], dtype=cp.float32)
    if args.tandt:
        print("Tanks and Temples dataset!")
        meta_fname = f"{config.scene.source_path}/transforms.json"
        with open(meta_fname) as file:
            meta = json.load(file)

        if "aabb_range" in meta:
            print("Find aabb_range in transforms.json")
            # bounds = (np.array(meta["aabb_range"]) - np.array(meta["sphere_center"])[..., None]) / meta["sphere_radius"]
            bounds = np.array(meta["aabb_range"], dtype=np.float32)
            print("bounds: ",bounds)
        else:
            bounds = np.array([[-1.0, 1.0], [-1.0, 1.0], [-1.0, 1.0]])
        global_bb_min = cp.array(bounds[:, 0], dtype=cp.float32)
        global_bb_max = cp.array(bounds[:, 1], dtype=cp.float32)
        print("Global bounding box min: ",global_bb_min)
        print("Global bounding box max: ",global_bb_max)
        # origin_tandt=cp.array(meta["sphere_center"], dtype=cp.float32)
        
    ####Fast dipole sums like for the zone to extract the implicit function ####
    if args.crop:
        object_bbox_min = np.array([-1.01, -1.01, -1.01, 1.0])[:3]
        object_bbox_max = np.array([ 1.01,  1.01,  1.01, 1.0])[:3]
        if args.center:
            point_cloud_center=cp.median(cp_positions,axis=0)
            extent=3.0
            global_bb_min=point_cloud_center - extent/2.0
            global_bb_max=point_cloud_center + extent/2.0
            #Translate along one axis to rebuild the mesh by blocks
            # global_bb_min[0]-=2*extent
            # global_bb_max[0]-=2*extent
            global_bb_min[1]-=extent
            global_bb_max[1]-=extent
            # global_bb_min[2]-=2*extent
            # global_bb_max[2]-=2*extent
            # global_bb_min[2]-=extent/2.0
            # global_bb_max[2]-=extent/2.0
        else:
            if(config.pointcloud.ply.bounding_sphere>0.0):
                global_bb_min = cp.array(object_bbox_min, dtype=cp.float32) * 1.0*config.pointcloud.ply.bounding_sphere
                global_bb_max = cp.array(object_bbox_max, dtype=cp.float32) * 1.0*config.pointcloud.ply.bounding_sphere #in fast_dipole

        # global_bb_min = cp.array(object_bbox_min, dtype=cp.float32) * 1.0
        # global_bb_max = cp.array(object_bbox_max, dtype=cp.float32) * 1.0
        print("Global bounding box min: ",global_bb_min)
        print("Global bounding box max: ",global_bb_max)

    num_voxels = args.num_voxels
    originx = cp.linspace(global_bb_min[0], global_bb_max[0], num_voxels, dtype=cp.float32)
    originy = cp.linspace(global_bb_min[1], global_bb_max[1], num_voxels, dtype=cp.float32)
    originz = global_bb_min[2].item()
    delta_z = ((global_bb_max[2] - global_bb_min[2]) / (num_voxels - 1)).item()

    ctx = u_ox.create_context(log=log)
    pipeline_options = ox.PipelineCompileOptions(
        traversable_graph_flags=ox.TraversableGraphFlags.ALLOW_SINGLE_GAS,
        num_payload_values=2,
        num_attribute_values=0,
        exception_flags=ox.ExceptionFlags.NONE,
        pipeline_launch_params_variable_name="params",
    )
    module = u_ox.create_module(
        ctx, pipeline_options, hard_support_3r=config.training.get("hard_gaussian_support_3r", True)
    )
    program_grps = u_ox.create_program_groups(ctx, module)
    pipeline = u_ox.create_pipeline(ctx, program_grps, pipeline_options)
    gas = u_ox.create_acceleration_structure(ctx, bboxes)
    sbt = u_ox.create_sbt(program_grps, cp_positions, cp_radii, cp_beta_vec)

    block_voxels = args.block_voxels
    if block_voxels < 0 or (block_voxels and block_voxels % 16):
        parser.error("--block_voxels must be zero or a positive multiple of 16")
    if block_voxels and args.save_field_ply:
        parser.error("--save_field_ply is not supported with --block_voxels")

    def evaluate_field_block(block_originx, block_originy, z0, nz_valid):
        return u_ox.launch_pipeline_implicit_fn(
            pipeline, sbt, gas, cp_factor_a, delta_z, block_originx, block_originy, originz,
            num_voxels_z=nz_valid, voxel_start_z=z0,
        )

    def block_starts(size, block_cells):
        # Starts are aligned with the CUDA slabs. Each block adds its rightmost
        # sample, so adjacent blocks share exactly one voxel while owning
        # disjoint marching-cubes cells.
        return list(range(0, size - 1, block_cells))

    b_max_np = global_bb_max.get()
    b_min_np = global_bb_min.get()

    if not block_voxels:
        if num_voxels % 16:
            parser.error("Dense extraction requires -num_voxels to be a multiple of 16")
        field = evaluate_field_block(originx, originy, 0, num_voxels)
        implicit_fn_values = from_dlpack(field).cpu()
        del field
        implicit_fn_values_np=implicit_fn_values.numpy()
        if args.save_field_ply:
            X = torch.linspace(global_bb_min[0].item(), global_bb_max[0].item(), num_voxels)
            Y = torch.linspace(global_bb_min[1].item(), global_bb_max[1].item(), num_voxels)
            Z = torch.linspace(global_bb_min[2].item(), global_bb_max[2].item(), num_voxels)
            xx, yy, zz = torch.meshgrid(X, Y, Z, indexing="ij")
            mask = implicit_fn_values != 0.5
            xx = xx[mask].numpy()
            yy = yy[mask].numpy()
            zz = zz[mask].numpy()
            field_samples = implicit_fn_values[mask].numpy()
            os.makedirs(mesh_dir, exist_ok=True)
            field_id = "initial" if initial_ply_mode else test_iter
            write_ply(
                os.path.join(mesh_dir, f"implicit_field_points_{field_id}.ply"),
                [xx, yy, zz, field_samples],
                ['x', 'y', 'z', 'implicit_fn_values'],
            )
        vertices, triangles = mcubes.marching_cubes(implicit_fn_values_np, 0.0)
        vertices = vertices / (num_voxels - 1.0) * (b_max_np - b_min_np)[None, :] + b_min_np[None, :]
    else:
        starts = block_starts(num_voxels, block_voxels)
        vertices_parts = []
        triangles_parts = []
        vertex_offset = 0
        total_blocks = len(starts) ** 3
        block_index = 0
        for x0 in starts:
            x1 = min(x0 + block_voxels + 1, num_voxels)
            for y0 in starts:
                y1 = min(y0 + block_voxels + 1, num_voxels)
                for z0 in starts:
                    z1 = min(z0 + block_voxels + 1, num_voxels)
                    block_index += 1
                    field = evaluate_field_block(
                        originx[x0:x1], originy[y0:y1],
                        z0, z1 - z0,
                    )
                    field_np = cp.asnumpy(field)
                    del field
                    cp.get_default_memory_pool().free_all_blocks()
                    block_vertices, block_triangles = mcubes.marching_cubes(field_np, 0.0)
                    if len(block_vertices):
                        block_vertices += np.array([x0, y0, z0], dtype=block_vertices.dtype)
                        block_vertices = block_vertices / (num_voxels - 1.0) * (b_max_np - b_min_np)[None, :] + b_min_np[None, :]
                        vertices_parts.append(block_vertices)
                        triangles_parts.append(block_triangles + vertex_offset)
                        vertex_offset += len(block_vertices)
                    print(
                        f"Block {block_index}/{total_blocks}: "
                        f"x={x0}:{x1}, y={y0}:{y1}, z={z0}:{z1}"
                    )
        if vertices_parts:
            vertices = np.concatenate(vertices_parts, axis=0)
            triangles = np.concatenate(triangles_parts, axis=0)
        else:
            vertices = np.empty((0, 3), dtype=np.float64)
            triangles = np.empty((0, 3), dtype=np.int64)
    scale_mesh=True #To reproduce fast dipole results
    if scale_mesh:
        #Test if tested_scene.scale_mats_np exist
        if hasattr(tested_scene,'scale_mats_np'):
            vertices = vertices * tested_scene.scale_mats_np[0][0, 0] + tested_scene.scale_mats_np[0][:3, 3][None]
        
        
    mesh = trimesh.Trimesh(vertices, triangles)
    # Keep the historical mesh filename used by the dataset launchers.
    if initial_ply_mode:
        name_mesh = "mesh_initial.ply"
    else:
        name_mesh = f"mesh_50_{test_iter}.ply"

    os.makedirs(mesh_dir, exist_ok=True)
    mesh_path = os.path.join(mesh_dir, name_mesh)
    mesh.export(mesh_path)
    print("Mesh saved: ", mesh_path)
