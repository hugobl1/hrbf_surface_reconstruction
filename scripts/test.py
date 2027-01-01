import torch
import numpy as np
import optix as ox
import cupy as cp
import logging
from tqdm import tqdm

from utils import general_utils as utilities
from utils.metrics_utils import PSNR
from utils.neural_background import load_background_from_payload

from optix_raycasting import optix_utils as u_ox

from torch.utils.dlpack import from_dlpack, to_dlpack

log = logging.getLogger(__name__)

with open('optix_raycasting/cuda_train/forward/vec_math.h') as f:
    code = f.read()
with open('utils/sh_utils.cu') as f:
    code += f.read()
cupy_module = cp.RawModule(code=code)
cuda_forward_sh = cupy_module.get_function('forward_sh')  

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def compute_cupy_rgb(camera_center,cupy_positions,cupy_color_features,
                          cp_sph_gauss_features,cp_bandwidth_sharpness,cp_lobe_axis,num_sph_gauss,
                          degree_sh):
  with torch.no_grad():
    num_points=len(cupy_positions)
    block_size=128
    num_blocks=(num_points+block_size-1)//block_size
    cupy_camera_center=cp.from_dlpack(to_dlpack(camera_center.contiguous()))
    cp_colors_rgb=cp.zeros((num_points,3),dtype=cp.float32)
    cuda_forward_sh((num_blocks,),(block_size,),
                      (cupy_camera_center,cupy_positions,cupy_color_features, cp_sph_gauss_features,cp_bandwidth_sharpness,cp_lobe_axis,
                      num_sph_gauss,
                      degree_sh,num_points,cp_colors_rgb))
    return cp_colors_rgb


def compute_camera_ray_dirs(camera):
  ys, xs = torch.meshgrid(
    torch.arange(camera.image_height, device=device, dtype=torch.float32),
    torch.arange(camera.image_width, device=device, dtype=torch.float32),
    indexing="ij",
  )
  idx_x = (xs + 0.5) / float(camera.image_width)
  idx_y = (ys + 0.5) / float(camera.image_height)
  pixel = 2.0 * torch.stack((idx_x - camera.Px, idx_y - camera.Py), dim=-1)

  cam_u = camera.world_view_transform[:3, 0]
  cam_v = camera.world_view_transform[:3, 1]
  cam_w = camera.world_view_transform[:3, 2]
  dirs = (
    pixel[..., 0:1] * torch.tan(torch.tensor(camera.FoVx / 2.0, device=device)) * cam_u
    + pixel[..., 1:2] * torch.tan(torch.tensor(camera.FoVy / 2.0, device=device)) * cam_v
    + cam_w
  )
  return torch.nn.functional.normalize(dirs, dim=-1)


def compute_camera_rays(camera):
  ray_dirs = compute_camera_ray_dirs(camera)
  ray_origins = camera.camera_center.to(device=ray_dirs.device, dtype=ray_dirs.dtype).view(1, 1, 3).expand_as(ray_dirs)
  return ray_origins, ray_dirs


def apply_neural_background(image, transmittance, background_model, camera):
  ray_origins, ray_dirs = compute_camera_rays(camera)
  ray_origins = ray_origins.reshape(-1, 3)
  ray_dirs = ray_dirs.reshape(-1, 3)
  chunks = []
  for start in range(0, ray_dirs.shape[0], 65536):
    chunks.append(background_model(ray_dirs[start:start + 65536], ray_origins[start:start + 65536]))
  bg = torch.cat(chunks, dim=0).reshape(camera.image_height, camera.image_width, 3)
  transmittance = transmittance.reshape(camera.image_height, camera.image_width).unsqueeze(-1)
  return image + transmittance * bg


def checkpoint_background(pointcloud):
    model = load_background_from_payload(pointcloud.background_payload, pointcloud.device)
    return model.eval() if model is not None else None


def inference(pointcloud, cam_list, max_prim_slice, rnd_sample, supersampling, white_background,
              culling=False, hit_prim_idx=None, background_model=None, hard_support_3r=True):
    images = render(
        pointcloud, cam_list, max_prim_slice, rnd_sample, supersampling, white_background,
        hard_support_3r=hard_support_3r, hit_prim_idx=hit_prim_idx, background_model=background_model,
    )
    targets = [cam.original_image.permute(1, 2, 0).detach().cpu().numpy().clip(0, 1) for cam in cam_list]
    return [PSNR(image, target) for image, target in zip(images, targets)], targets, images


def render(pointcloud, cam_list, max_prim_slice, rnd_sample, supersampling, white_background,
           hard_support_3r=True, hit_prim_idx=None, background_model=None):
    if background_model is not None:
        white_background = False
    if hit_prim_idx is None:
        buffer_size = (
            supersampling[0] * supersampling[1] * cam_list[0].image_height
            * cam_list[0].image_width * max_prim_slice
        )
        hit_prim_idx = cp.zeros(buffer_size, dtype=cp.int32)

    with torch.no_grad():
        images_list = []
        ctx = u_ox.create_context(log=log)
        pipeline_options = ox.PipelineCompileOptions(
            traversable_graph_flags=ox.TraversableGraphFlags.ALLOW_SINGLE_GAS,
            num_payload_values=1,
            num_attribute_values=0,
            exception_flags=ox.ExceptionFlags.NONE,
            pipeline_launch_params_variable_name="params",
        )
        module = u_ox.create_module(
            ctx, pipeline_options, stage="test", hard_support_3r=hard_support_3r,
            radiance_mode=pointcloud.radiance_mode,
        )
        program_grps = u_ox.create_program_groups(ctx, module)
        pipeline = u_ox.create_pipeline(ctx, program_grps, pipeline_options)

        (
            cp_positions, cp_factor_a, cp_factor_b, cp_radii, cp_normals,
            cp_color_features, cp_sph_gauss_features, cp_bandwidth_sharpness, cp_lobe_axis,
        ) = utilities.torch2cupy(
            pointcloud.positions, pointcloud.get_factor_a(), pointcloud.get_factor_b(),
            pointcloud.get_scale(), pointcloud.get_normalized_normal(),
            pointcloud.get_color_features().reshape(-1),
            pointcloud.sph_gauss_features.reshape(-1),
            pointcloud.get_bandwidth_sharpness().reshape(-1),
            pointcloud.get_normalized_lobe_axis().reshape(-1),
        )
        bboxes = u_ox.compute_spheres_bbox(cp_positions, cp_radii)
        bb_min = bboxes[:, :3].min(axis=0)
        bb_max = bboxes[:, 3:].max(axis=0)
        gas = u_ox.create_acceleration_structure(ctx, bboxes)
        sbt = u_ox.create_sbt(program_grps, cp_positions, cp_radii, cp_normals)
        order_sh = int(np.sqrt(pointcloud.spherical_harmonics.shape[2] + 1).item() - 1)

        for cam in tqdm(cam_list):
            cp_color_features_rgb = compute_cupy_rgb(
                cam.camera_center, cp_positions, cp_color_features, cp_sph_gauss_features,
                cp_bandwidth_sharpness, cp_lobe_axis, pointcloud.num_sph_gauss, order_sh,
            )
            rendered = u_ox.launch_pipeline_test(
                pipeline, sbt, gas, bb_min, bb_max, cam, pointcloud.get_global_scale(),
                cp_color_features_rgb, cp_positions, cp_factor_a, cp_factor_b, cp_radii, cp_normals,
                max_prim_slice=max_prim_slice, rnd_sample=rnd_sample, supersampling=supersampling,
                white_background=white_background, hit_prim_idx=hit_prim_idx,
                return_transmittance=background_model is not None,
            )
            if background_model is not None:
                ray_colors, ray_transmittance = rendered
            else:
                ray_colors = rendered
                ray_transmittance = None

            ray_colors = from_dlpack(ray_colors)
            ray_colors_mean = utilities.reduce_supersampling(
                cam.image_width, cam.image_height, ray_colors, supersampling
            )
            if background_model is not None:
                ray_transmittance = from_dlpack(ray_transmittance)
                transmittance_mean = utilities.reduce_supersampling(
                    cam.image_width, cam.image_height, ray_transmittance[:, None].repeat(1, 3), supersampling,
                )[..., 0]
                ray_colors_mean = apply_neural_background(
                    ray_colors_mean, transmittance_mean, background_model, cam
                )

            ray_colors_numpy = ray_colors_mean.detach().cpu().numpy().clip(0, 1)
            images_list.append(ray_colors_numpy)

        return images_list
