import logging, random, os, math
import torch
import numpy as np
import matplotlib.pyplot as plt
import optix as ox
import cupy as cp
import time
from pathlib import Path

from tqdm import tqdm
from classes import point_cloud,scene

from optix_raycasting import optix_utils as u_ox
from optix_raycasting import render_optix as r_ox

from scripts import test
from utils import general_utils as utilities
from utils.optim_utils import define_optimizer_manager
from utils.loss_utils import l1_loss, ssim
from lpipsPyTorch import lpips

from utils.graphics_utils import fov2focal
from utils.neural_background import NeuralBackground, make_background_payload, load_background_from_payload
from utils.geometry_regularization import build_geometry_regularizer, hrbf_l2_terms
from utils import surface_roots

log = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
  bg = predict_neural_background(background_model, camera)
  transmittance = transmittance.reshape(camera.image_height, camera.image_width).unsqueeze(0)
  return image + transmittance * bg


def predict_neural_background(background_model, camera):
  ray_origins, ray_dirs = compute_camera_rays(camera)
  ray_origins = ray_origins.reshape(-1, 3)
  ray_dirs = ray_dirs.reshape(-1, 3)

  chunks = []
  for start in range(0, ray_dirs.shape[0], 65536):
    chunks.append(background_model(ray_dirs[start:start + 65536], ray_origins[start:start + 65536]))
  bg = torch.cat(chunks, dim=0).reshape(camera.image_height, camera.image_width, 3)
  return bg.permute(2, 0, 1)


def support_direction_consistency_loss(normals, sample_count=65536, neighbor_window=8):
  """Cheap local consistency for Hermite support directions.

  This regularizes the parameter directions used by beta=factor_b*n. It is not
  the true implicit normal consistency. The locality is approximate and relies
  on the periodic Z-order reordering already used during training.
  """
  n_points = normals.shape[0]
  neighbor_window = int(neighbor_window)
  sample_count = int(sample_count)
  if sample_count <= 0 or neighbor_window <= 0 or n_points <= neighbor_window:
    return normals.new_zeros(())

  n = torch.nn.functional.normalize(normals, dim=1)
  pair_count = min(sample_count, n_points - neighbor_window)
  i = torch.randint(0, n_points - neighbor_window, (pair_count,), device=normals.device)
  offset = torch.randint(1, neighbor_window + 1, (pair_count,), device=normals.device)
  j = i + offset
  dots = (n[i] * n[j]).sum(dim=1).abs().clamp(0.0, 1.0)
  return (1.0 - dots).mean()

@torch.no_grad()
def propose_surface_growing_points(pointcloud, camera, cfg_grow):
  n_rays = int(getattr(cfg_grow, "n_rays", 1024) or 1024)
  hit_radius_factor = float(getattr(cfg_grow, "hit_radius_factor", 3.0) or 3.0)
  max_candidates = int(getattr(cfg_grow, "max_candidates", 512) or 512)
  chunk_size = int(getattr(cfg_grow, "chunk_size", 128) or 128)
  max_support_points = int(getattr(cfg_grow, "max_support_points_per_grow", 100000) or 100000)

  if n_rays <= 0 or len(pointcloud.positions) == 0:
    return torch.empty((0, 3), dtype=pointcloud.positions.dtype, device=device)

  ray_origins, ray_dirs = compute_camera_rays(camera)
  ray_origins = ray_origins.reshape(-1, 3)
  ray_dirs = ray_dirs.reshape(-1, 3)

  total_rays = ray_dirs.shape[0]
  sample_count = min(n_rays, total_rays)
  ray_idx = torch.randint(0, total_rays, (sample_count,), device=device)
  origins = ray_origins[ray_idx]
  dirs = ray_dirs[ray_idx]

  positions = pointcloud.positions.detach()
  radii = pointcloud.get_scale().detach().reshape(-1)
  if max_support_points > 0 and positions.shape[0] > max_support_points:
    support_idx = torch.randperm(positions.shape[0], device=device)[:max_support_points]
    positions = positions[support_idx]
    radii = radii[support_idx]

  candidates = []
  for start in range(0, sample_count, chunk_size):
    o = origins[start:start + chunk_size]
    d = dirs[start:start + chunk_size]
    rel = positions[None, :, :] - o[:, None, :]
    t = (rel * d[:, None, :]).sum(dim=2)
    valid_front = t > camera.znear
    closest = o[:, None, :] + t[:, :, None] * d[:, None, :]
    perp = torch.norm(positions[None, :, :] - closest, dim=2)
    hit_limit = torch.clamp(hit_radius_factor * radii[None, :], min=1e-6)
    masked_perp = torch.where(valid_front & (perp <= hit_limit), perp, torch.full_like(perp, float("inf")))
    best_perp, best_idx = masked_perp.min(dim=1)
    valid = torch.isfinite(best_perp)
    if valid.any():
      hit_t = t[torch.arange(t.shape[0], device=device), best_idx]
      candidates.append(o[valid] + d[valid] * hit_t[valid, None])

  if not candidates:
    return torch.empty((0, 3), dtype=pointcloud.positions.dtype, device=device)

  candidates = torch.cat(candidates, dim=0)
  if candidates.shape[0] > max_candidates:
    candidates = candidates[torch.randperm(candidates.shape[0], device=device)[:max_candidates]]
  return candidates.contiguous()


@torch.no_grad()
def propose_rendered_surface_growing_points(
    pointcloud,
    camera,
    cfg_grow,
    ray_transmittance,
    hit_prim_idx,
    max_prim_slice,
    supersampling=(1, 1)):
  """Propose grow candidates from the actual rendered ray opacity.

  This is closer to Fast Dipole Sums than the geometric fallback above: rays are
  selected only when the renderer accumulated enough opacity, then the candidate
  is placed on the closest rendered support primitive along that ray.
  """
  n_rays = int(getattr(cfg_grow, "n_rays", 1024) or 1024)
  max_candidates = int(getattr(cfg_grow, "max_candidates", 512) or 512)
  opacity_threshold = float(getattr(cfg_grow, "opacity_threshold", 0.5) or 0.5)
  selection = str(getattr(cfg_grow, "ray_selection", "random"))

  if (
      n_rays <= 0
      or len(pointcloud.positions) == 0
      or ray_transmittance is None
      or hit_prim_idx is None
      or max_prim_slice <= 0):
    return torch.empty((0, 3), dtype=pointcloud.positions.dtype, device=device)

  if tuple(supersampling) != (1, 1):
    return propose_surface_growing_points(pointcloud, camera, cfg_grow)

  ray_transmittance = ray_transmittance.detach().reshape(-1)
  total_rays = int(camera.image_width * camera.image_height)
  if ray_transmittance.numel() != total_rays:
    return propose_surface_growing_points(pointcloud, camera, cfg_grow)

  opacity = 1.0 - ray_transmittance
  valid_ray_idx = torch.nonzero(opacity >= opacity_threshold, as_tuple=False).flatten()
  if valid_ray_idx.numel() == 0:
    return torch.empty((0, 3), dtype=pointcloud.positions.dtype, device=device)

  sample_count = min(n_rays, valid_ray_idx.numel())
  if selection == "topk":
    _, order = torch.topk(opacity[valid_ray_idx], k=sample_count, largest=True)
    ray_idx = valid_ray_idx[order]
  else:
    ray_idx = valid_ray_idx[torch.randperm(valid_ray_idx.numel(), device=device)[:sample_count]]

  ray_idx = ray_idx.contiguous()
  ray_idx_cp = utilities.torch2cupy(ray_idx)[0]
  hit_rows_cp = hit_prim_idx.reshape((-1, max_prim_slice))[ray_idx_cp].copy()
  hit_rows = torch.from_dlpack(hit_rows_cp).to(device=device, dtype=torch.long)

  valid_hits = (hit_rows >= 0) & (hit_rows < len(pointcloud.positions))
  if valid_hits.sum() == 0:
    return torch.empty((0, 3), dtype=pointcloud.positions.dtype, device=device)

  ray_origins, ray_dirs = compute_camera_rays(camera)
  origins = ray_origins.reshape(-1, 3)[ray_idx]
  dirs = ray_dirs.reshape(-1, 3)[ray_idx]

  safe_hit_idx = torch.clamp(hit_rows, min=0, max=max(len(pointcloud.positions) - 1, 0))
  hit_positions = pointcloud.positions.detach()[safe_hit_idx]
  t = ((hit_positions - origins[:, None, :]) * dirs[:, None, :]).sum(dim=2)
  inf = torch.full_like(t, float("inf"))
  t = torch.where(valid_hits & (t > camera.znear), t, inf)
  best_t, _ = t.min(dim=1)
  valid = torch.isfinite(best_t)
  if valid.sum() == 0:
    return torch.empty((0, 3), dtype=pointcloud.positions.dtype, device=device)

  candidates = origins[valid] + dirs[valid] * best_t[valid, None]
  if candidates.shape[0] > max_candidates:
    candidates = candidates[torch.randperm(candidates.shape[0], device=device)[:max_candidates]]
  return candidates.contiguous()


@torch.no_grad()
def propose_observation_anchor_points(pointcloud, camera, cfg_grow, rendered_image,
                                      gt_image, ray_transmittance):
  """Select initial surface anchors where the current view is poorly explained.

  The immutable initialization cloud supplies a plausible 3D depth. Candidates
  are ranked using image residual and missing opacity, then the generic exact
  distance filter in ``grow_points_from_surface_hits`` rejects already-covered
  anchors. This uses no scene-specific mask or spatial prior.
  """
  anchors = getattr(pointcloud, "initial_anchor_positions", None)
  if anchors is None or anchors.numel() == 0:
    return pointcloud.positions.new_empty((0, 3))
  sample_count = min(
    int(getattr(cfg_grow, "anchor_sample_count", 100000) or 100000), len(anchors)
  )
  consensus_views = int(getattr(cfg_grow, "anchor_consensus_views", 1) or 1)
  max_candidates = int(getattr(cfg_grow, "max_candidates", 4096) or 4096)
  min_error = float(getattr(cfg_grow, "anchor_min_photometric_error", 0.05))
  opacity_weight = float(getattr(cfg_grow, "anchor_opacity_weight", 1.0))
  cached_sample = getattr(pointcloud, "initial_anchor_sample_indices", None)
  if cached_sample is None or len(cached_sample) != sample_count:
    # Reusing a spatially uniform reservoir makes cross-view evidence refer to
    # the same physical anchors. Randomly drawing a new 10% subset per refresh
    # makes genuine two-view agreement unnecessarily rare.
    pointcloud.initial_anchor_sample_indices = torch.randperm(
      len(anchors), device=anchors.device
    )[:sample_count]
    cached_sample = pointcloud.initial_anchor_sample_indices
  sampled_idx = cached_sample
  sampled = anchors[sampled_idx]

  R = torch.as_tensor(camera.R, dtype=sampled.dtype, device=sampled.device)
  T = torch.as_tensor(camera.T, dtype=sampled.dtype, device=sampled.device)
  camera_xyz = sampled @ R + T[None, :]
  z = camera_xyz[:, 2]
  fx = float(fov2focal(camera.FoVx, camera.image_width))
  fy = float(fov2focal(camera.FoVy, camera.image_height))
  x = torch.round(camera_xyz[:, 0] / z.clamp_min(1e-6) * fx + camera.image_width / 2).long()
  y = torch.round(camera_xyz[:, 1] / z.clamp_min(1e-6) * fy + camera.image_height / 2).long()
  valid = ((z > float(camera.znear)) & (x >= 0) & (x < camera.image_width)
           & (y >= 0) & (y < camera.image_height))
  if not valid.any():
    return sampled.new_empty((0, 3))
  sampled, sampled_idx, x, y, z = (
    sampled[valid], sampled_idx[valid], x[valid], y[valid], z[valid]
  )

  # Keep the nearest initialization sample per pixel. This prevents a dense
  # depth column from consuming the complete candidate budget.
  pixel = y * camera.image_width + x
  nearest = torch.full(
    (camera.image_width * camera.image_height,), float("inf"),
    dtype=z.dtype, device=z.device,
  )
  nearest.scatter_reduce_(0, pixel, z, reduce="amin", include_self=True)
  front = z <= nearest[pixel] + 1e-5
  sampled, sampled_idx, x, y, pixel = (
    sampled[front], sampled_idx[front], x[front], y[front], pixel[front]
  )

  residual = torch.mean(torch.abs(rendered_image[:, y, x] - gt_image[:, y, x]), dim=0)
  keep = residual >= min_error
  if not keep.any():
    return sampled.new_empty((0, 3))
  sampled, sampled_idx, residual, pixel = (
    sampled[keep], sampled_idx[keep], residual[keep], pixel[keep]
  )
  if ray_transmittance is not None and ray_transmittance.numel() == camera.image_width * camera.image_height:
    missing_opacity = ray_transmittance.detach().reshape(-1)[pixel].clamp(0.0, 1.0)
    score = residual * (1.0 + opacity_weight * missing_opacity)
  else:
    score = residual
  if consensus_views > 1:
    cached_views = getattr(pointcloud, "initial_anchor_view_ids", None)
    if (cached_views is None or len(cached_views) != len(anchors)
        or cached_views.shape[1] != consensus_views):
      # A small fixed list is preferable to a scalar vote count: it guarantees
      # that a repeatedly sampled camera cannot masquerade as multiview support.
      pointcloud.initial_anchor_view_ids = torch.full(
        (len(anchors), consensus_views), -1, dtype=torch.int32,
        device=anchors.device,
      )
      cached_views = pointcloud.initial_anchor_view_ids
    camera_id = int(getattr(camera, "uid", -1))
    sampled_views = cached_views[sampled_idx]
    unseen = ~(sampled_views == camera_id).any(dim=1)
    empty_slot = sampled_views == -1
    can_record = unseen & empty_slot.any(dim=1)
    if can_record.any():
      rows = sampled_idx[can_record]
      slots = empty_slot[can_record].to(torch.int32).argmax(dim=1)
      cached_views[rows, slots] = camera_id
    agreed = (cached_views[sampled_idx] != -1).all(dim=1)
    sampled, sampled_idx, score = sampled[agreed], sampled_idx[agreed], score[agreed]
    if not len(sampled):
      return anchors.new_empty((0, 3))
  if len(sampled) > max_candidates:
    keep = torch.topk(score, k=max_candidates, largest=True).indices
    sampled, sampled_idx = sampled[keep], sampled_idx[keep]
  if consensus_views > 1:
    pointcloud.initial_anchor_view_ids[sampled_idx] = -1
  return sampled.contiguous()


@torch.no_grad()
def filter_anchors_by_first_surface_depth(pointcloud, camera, cfg_grow,
                                          candidates, root_finder, context):
  """Keep anchors that precede the current implicit first hit on their ray.

  This distinguishes a geometric hole from a purely photometric residual.  The
  threshold is dimensionless (a fraction of camera-to-anchor depth), so the
  criterion transfers across scenes without a scene-specific metric scale.
  """
  if candidates.numel() == 0:
    return candidates
  origin = camera.camera_center.to(
    device=candidates.device, dtype=candidates.dtype
  ).reshape(1, 3)
  ray = candidates - origin
  anchor_t = torch.norm(ray, dim=1).clamp_min(1e-8)
  directions = ray / anchor_t[:, None]
  origins = origin.expand_as(directions).contiguous()
  result = root_finder(
    pointcloud, origins, directions.contiguous(), context,
    tolerance=float(getattr(cfg_grow, "anchor_root_tolerance", 1e-3)),
  )
  valid = result["valid_mask"].to(device=candidates.device)
  root_t = torch.full_like(anchor_t, float("inf"))
  root_t[valid] = result["root_t"].to(device=candidates.device, dtype=anchor_t.dtype)
  relative_gap = float(getattr(cfg_grow, "anchor_min_relative_depth_gap", 1e-3))
  keep = anchor_t + relative_gap * anchor_t < root_t
  if not bool(getattr(cfg_grow, "anchor_accept_missing_root", True)):
    keep &= valid
  print(
    "DEPTH_GAP_GROWING",
    f"proposed={len(candidates)} valid_roots={int(valid.sum())}",
    f"accepted={int(keep.sum())} relative_gap={relative_gap:g}",
    f"root_ms={result['elapsed_ms']:.3f}",
  )
  return candidates[keep].contiguous()


def _append_live_metrics(metrics_path, row):
  header = ["iteration", "psnr", "loss", "l1", "reg", "reg_a", "reg_b", "entropy", "num_points", "global_scale"]
  write_header = not os.path.exists(metrics_path)
  with open(metrics_path, "a") as f:
    if write_header:
      f.write("\t".join(header) + "\n")
    f.write("\t".join(str(row[key]) for key in header) + "\n")

def train(config, quiet=True, loss_hook=None):
  training_seed = getattr(config.training, "seed", None)
  if training_seed is not None:
    training_seed = int(training_seed)
    random.seed(training_seed)
    np.random.seed(training_seed)
    torch.manual_seed(training_seed)
    torch.cuda.manual_seed_all(training_seed)
    cp.random.seed(training_seed)

  mempool = cp.get_default_memory_pool()

  checkpoint_iter = int(getattr(config.training, "checkpoint", 0) or 0)
  restore_checkpoint = bool(getattr(config.training, "restore_checkpoint", False))

  if (checkpoint_iter > 0 or restore_checkpoint) and config.pointcloud.init_method == "ply":
    config.pointcloud.ply.init_solver = "random"

  learnable_point_cloud=point_cloud.PointCloud(data_type=config.pointcloud.data_type,device=device)
  opt_scene=scene.Scene(config=config,pointcloud=learnable_point_cloud,train_resolution_radii=config.scene.train_resolution_radii,test_resolution_radii=config.scene.test_resolution_radii)
  opt_scene.pointcloud.ensure_grown_iterations()

  opt_scene.pointcloud.check_contiguous()

  losses = []
  mean_psnr_train = []
  mean_psnr_test = []
  
  supersampling=(config.training.supersampling_x,config.training.supersampling_y)
  buffer_size=supersampling[0]*supersampling[1]*opt_scene.getTrainCameras()[0].image_height*opt_scene.getTrainCameras()[0].image_width*config.training.max_prim_slice
  hit_prim_idx=cp.zeros((buffer_size),dtype=cp.int32)

  if not quiet:
    print("config.scene.source_path",config.scene.source_path)
    print("Number of points:",opt_scene.pointcloud.positions.shape[0])
    print("Number of iterations:",config.training.n_iters)

  config.training.optimization.position.init_lr = float(opt_scene.cameras_extent)*config.training.optimization.position.init_lr
  config.training.optimization.position.final_lr = float(opt_scene.cameras_extent)*config.training.optimization.position.final_lr
  [optim_manag_positions,optim_manag_rgb,optim_manag_spherical_harmonics,optim_manag_factor_a,optim_manag_factor_b,optim_manag_global_scale,optim_manag_radii,optim_manag_normals,optim_manag_sph_gauss_features,optim_manag_bandwidth_sharpness,optim_manag_lobe_axis]=define_optimizer_manager(config.training.optimization,opt_scene.pointcloud,[],[],[],[],[],[],[],[],[],[],[])
  opt_scene.pointcloud.setup_optimizers({"xyz":optim_manag_positions,"rgb":optim_manag_rgb,"sh":optim_manag_spherical_harmonics,
                                         "factor_a":optim_manag_factor_a,"factor_b":optim_manag_factor_b,
                                         "global_scale":optim_manag_global_scale,
                                        "radii":optim_manag_radii,"normals":optim_manag_normals,
                                        "sph_gauss_features":optim_manag_sph_gauss_features,
                                        "bandwidth_sharpness":optim_manag_bandwidth_sharpness,
                                        "lobe_axis":optim_manag_lobe_axis})
  opt_scene.pointcloud.optim_managers.save_lr()

  cfg_train=config.training
  configured_geometry_regularizer = build_geometry_regularizer(config)
  if loss_hook is not None and configured_geometry_regularizer is not None:
    raise ValueError(
      "Configure training.geometry_regularization or pass loss_hook, not both"
    )
  geometry_regularizer = (
    loss_hook if loss_hook is not None else configured_geometry_regularizer
  )
  growing_root_finder = None
  if geometry_regularizer is not None and hasattr(geometry_regularizer, "warmup"):
    geometry_regularizer.warmup(opt_scene.pointcloud)
  if configured_geometry_regularizer is not None:
    surface_roots.clear_diagnostics()
  live_viewer_save_interval = int(getattr(cfg_train, "live_viewer_save_interval", 0) or 0)
  checkpoint_interval = int(getattr(cfg_train, "checkpoint_interval", 2000) or 0)
  save_initial_checkpoint = bool(getattr(cfg_train, "save_initial_checkpoint", True))
  live_viewer_keep_checkpoints = max(
    1, int(getattr(cfg_train, "live_viewer_keep_checkpoints", 2) or 2)
  )
  live_metrics_interval = int(getattr(cfg_train, "live_metrics_interval", live_viewer_save_interval) or 0)
  live_metrics_path = os.path.join(config.save.metrics, "live_metrics.tsv")
  monitor_iterations = {
    int(value) for value in (getattr(cfg_train, "monitor_iterations", []) or [])
  }
  monitor_num_views = int(getattr(cfg_train, "monitor_num_views", 4) or 4)
  use_neural_background = bool(getattr(cfg_train, "use_neural_background", False))
  lambda_entropy = float(getattr(cfg_train, "lambda_entropy_loss", 0.0) or 0.0)
  lambda_support_direction = float(getattr(cfg_train, "lambda_support_direction_consistency", 0.0) or 0.0)
  support_direction_sample_count = int(getattr(cfg_train, "support_direction_sample_count", 65536) or 65536)
  support_direction_neighbor_window = int(getattr(cfg_train, "support_direction_neighbor_window", 8) or 8)
  hrbf_weights = getattr(cfg_train, "hrbf_l2_weights", None)
  if hrbf_weights is None:
    base_weight = float(getattr(cfg_train, "lambda_reg_weights", 0.0) or 0.0)
    weight_a = getattr(cfg_train, "lambda_reg_factor_a", None)
    weight_b = getattr(cfg_train, "lambda_reg_factor_b", None)
    weight_a = base_weight * 1e-3 if weight_a is None else float(weight_a)
    weight_b = base_weight * 1e-2 if weight_b is None else float(weight_b)
  else:
    weight_a, weight_b = hrbf_weights
  if lambda_support_direction > 0.0:
    opt_scene.pointcloud.reorder_zordercurve()
  profile_timing = bool(getattr(cfg_train, "profile_timing", False))
  save_debug_images = bool(getattr(cfg_train, "save_debug_images", False))
  check_grad_anomaly = bool(getattr(cfg_train, "check_grad_anomaly", False))
  skip_final_eval = bool(getattr(cfg_train, "skip_final_eval", False))
  optix_sync_launches = bool(getattr(cfg_train, "optix_sync_launches", True))
  optix_gas_update = bool(getattr(cfg_train, "optix_gas_update", False))
  optix_gas_rebuild_interval = int(getattr(cfg_train, "optix_gas_rebuild_interval", 0) or 0)
  max_scale = float(getattr(cfg_train, "max_scale", -1.0) or -1.0)
  surface_growing_cfg = getattr(cfg_train, "surface_growing", None)
  surface_growing_enabled = bool(getattr(surface_growing_cfg, "enabled", False)) if surface_growing_cfg is not None else False
  background_model = None
  background_optimizer = None
  if use_neural_background:
    background_type = str(getattr(cfg_train, "neural_background_type", "outside_tcnn"))
    resolution = int(getattr(cfg_train, "neural_background_resolution", 64))
    n_samples = int(getattr(cfg_train, "neural_background_n_samples", 8))
    outside_radius = float(getattr(cfg_train, "neural_background_outside_radius", 1.0))
    outside_depth = float(getattr(cfg_train, "neural_background_outside_depth", 4.0))
    lr = float(getattr(cfg_train, "neural_background_lr", 3e-3))
    background_model = NeuralBackground(
      background_type=background_type,
      resolution=resolution,
      n_samples=n_samples,
      outside_radius=outside_radius,
      outside_depth=outside_depth,
    ).to(device)
    background_optimizer = torch.optim.Adam(background_model.parameters(), lr=lr)

  viewpoint_stack = None

  first_iter=0
  if checkpoint_iter > 0 or restore_checkpoint:
    first_iter=opt_scene.pointcloud.restore_model(checkpoint_iter,config.training.checkpoint_folder,config.training.optimization)
    opt_scene.pointcloud.ensure_grown_iterations()
    if use_neural_background and getattr(opt_scene.pointcloud, "background_payload", None):
      payload = opt_scene.pointcloud.background_payload
      restored_background_model = load_background_from_payload(payload, device)
      if restored_background_model is not None:
        background_model = restored_background_model
      background_optimizer = torch.optim.Adam(background_model.parameters(), lr=lr)
      if restored_background_model is not None and "optimizer_state_dict" in payload:
        background_optimizer.load_state_dict(payload["optimizer_state_dict"])
        for param_group in background_optimizer.param_groups:
          param_group["lr"] = lr

  def save_training_model(iteration):
    opt_scene.pointcloud.save_model(
      iteration,
      config.save.models,
      background_payload=make_background_payload(background_model, background_optimizer),
    )

  def prune_live_checkpoints():
    """Keep iteration zero plus a small rolling window for the live viewer."""
    models_dir = Path(config.save.models)
    numbered = []
    for path in models_dir.glob("chkpnt*.pth"):
      suffix = path.stem.removeprefix("chkpnt")
      if suffix.isdigit() and int(suffix) != 0:
        numbered.append((int(suffix), path))
    numbered.sort()
    for _, path in numbered[:-live_viewer_keep_checkpoints]:
      path.unlink(missing_ok=True)

  def save_monitor_renders(iteration):
    """Save a small, deterministic set of test views for visual monitoring."""
    cameras = opt_scene.getTestCameras(config.scene.test_resolution_radii)
    split = "test"
    if not cameras:
      cameras = opt_scene.getTrainCameras(config.scene.train_resolution_radii)
      split = "train"
    if not cameras:
      return

    count = min(monitor_num_views, len(cameras))
    indices = np.linspace(0, len(cameras) - 1, num=count, dtype=int).tolist()
    selected = [cameras[index] for index in indices]
    _, ground_truth, rendered = test.inference(
      opt_scene.pointcloud,
      selected,
      config.training.max_prim_slice,
      rnd_sample=config.training.rnd_sample,
      supersampling=(config.training.supersampling_x, config.training.supersampling_y),
      white_background=(config.scene.white_background and not use_neural_background),
      hit_prim_idx=hit_prim_idx,
      background_model=background_model if use_neural_background else None,
      hard_support_3r=bool(getattr(config.training, "hard_gaussian_support_3r", True)),
    )
    output_dir = os.path.join(config.save.screenshots, "monitor", f"iter_{iteration:06d}")
    os.makedirs(output_dir, exist_ok=True)
    for camera_index, gt_image, rendered_image in zip(indices, ground_truth, rendered):
      stem = f"{split}_view_{camera_index:04d}"
      plt.imsave(os.path.join(output_dir, stem + "_gt.png"), gt_image)
      plt.imsave(os.path.join(output_dir, stem + "_pred.png"), rendered_image)

  start_time = time.time()

  dict_time={}
  dict_time["forward"]=[]
  dict_time["time_to_prepare"]=[]
  dict_time["time_to_compute_rgb"]=[]
  dict_time["time_to_render"]=[]
  dict_time["time_to_backward"]=[]
  dict_time["autograd_backward"]=[]
  dict_time["time_add_gradient"]=[]
  loss=[]
  last_psnr_value = 0.0
  
  for iter in tqdm(range(first_iter,config.training.n_iters)):
    with torch.no_grad():
      opt_scene.pointcloud.clamp_grown_radii()
      if max_scale > 0.0:
        opt_scene.pointcloud.radii.clamp_(max=math.log(max_scale))
      if iter==0:
        for camera in opt_scene.getTrainCameras():
          dists_cam_gauss = torch.norm(opt_scene.pointcloud.positions-camera.camera_center[None,:],dim=1)
          camera_max_scale = torch.clamp(0.02*dists_cam_gauss.flatten(),min=0.05,max=5.0)
          log_max_scale = torch.log(camera_max_scale)
          opt_scene.pointcloud.radii[opt_scene.pointcloud.radii>log_max_scale]=log_max_scale[opt_scene.pointcloud.radii>log_max_scale]

    
    
    # Pick a random Camera
    if not viewpoint_stack:
        viewpoint_stack = opt_scene.getTrainCameras(config.scene.train_resolution_radii).copy()

    viewpoint_cam = viewpoint_stack.pop(random.randint(0, len(viewpoint_stack)-1))
    # viewpoint_cam=viewpoint_stack.pop(0)
    gt_image = viewpoint_cam.original_image.cuda()
    # with torch.no_grad():
    #   opt_scene.pointcloud.factor_a*=0.0
    if iter==first_iter and save_initial_checkpoint:
      save_training_model(iter)
    if iter==first_iter:
      ################# OPTIX #################
      ctx=u_ox.create_context(log=log)
      pipeline_options = ox.PipelineCompileOptions(traversable_graph_flags=ox.TraversableGraphFlags.ALLOW_SINGLE_GAS,
                                                num_payload_values=1,
                                                num_attribute_values=0,
                                                exception_flags=ox.ExceptionFlags.NONE,
                                                pipeline_launch_params_variable_name="params")
      hard_support_3r = bool(getattr(cfg_train, "hard_gaussian_support_3r", True))
      module_fwd = u_ox.create_module(
        ctx, pipeline_options, stage="forward", hard_support_3r=hard_support_3r,
        radiance_mode=opt_scene.pointcloud.radiance_mode,
      )
      program_grps_fwd = u_ox.create_program_groups(ctx, module_fwd)
      pipeline_fwd = u_ox.create_pipeline(ctx, program_grps_fwd, pipeline_options)
      module_bwd = u_ox.create_module(
        ctx, pipeline_options, stage="backward", hard_support_3r=hard_support_3r,
        radiance_mode=opt_scene.pointcloud.radiance_mode,
      )
      program_grps_bwd = u_ox.create_program_groups(ctx, module_bwd)
      pipeline_bwd = u_ox.create_pipeline(ctx, program_grps_bwd, pipeline_options)

      with torch.no_grad():
        # opt_scene.pointcloud.radii[opt_scene.pointcloud.radii>0.1]=0.1
        cp_positions, cp_radii=utilities.torch2cupy(opt_scene.pointcloud.positions,opt_scene.pointcloud.get_scale())
      bboxes = u_ox.compute_spheres_bbox(cp_positions,cp_radii)

      gas = u_ox.create_acceleration_structure(ctx, bboxes)
      gas_prim_count = len(opt_scene.pointcloud.positions)


    current_prim_count = len(opt_scene.pointcloud.positions)
    periodic_rebuild = optix_gas_rebuild_interval > 0 and iter > first_iter and iter % optix_gas_rebuild_interval == 0
    update = optix_gas_update and current_prim_count == gas_prim_count and not periodic_rebuild
    grow_from_iter = int(getattr(surface_growing_cfg, "from_iter", 500) or 500) if surface_growing_enabled else 0
    grow_until_iter = int(getattr(surface_growing_cfg, "until_iter", 5000) or 5000) if surface_growing_enabled else 0
    grow_interval = int(getattr(surface_growing_cfg, "interval", 500) or 500) if surface_growing_enabled else 0
    surface_growing_due = (
      surface_growing_enabled
      and iter > 0
      and iter >= grow_from_iter
      and iter <= grow_until_iter
      and grow_interval > 0
      and iter % grow_interval == 0
    )
    surface_growing_strategy = str(getattr(surface_growing_cfg, "strategy", "rendered")) if surface_growing_enabled else "none"
    if surface_growing_due and surface_growing_strategy == "rendered":
      hit_prim_idx.fill(-1)
    
    settings = r_ox.RenderOptixSettings(
        ctx, update, gas, program_grps_fwd, pipeline_fwd,
        program_grps_bwd, pipeline_bwd, viewpoint_cam,
        config.training.max_prim_slice, opt_scene.pointcloud.num_sph_gauss,
        iteration=iter,
        jitter=config.training.jitter,
        rnd_sample=config.training.rnd_sample,
        supersampling=(config.training.supersampling_x, config.training.supersampling_y),
        white_background=(config.scene.white_background and not use_neural_background),
        hit_prim_idx=hit_prim_idx,
        profile_timing=profile_timing,
        check_grad_anomaly=check_grad_anomaly,
        sync_launches=optix_sync_launches,
        use_transmittance_grad=use_neural_background,
        use_entropy_grad=lambda_entropy > 0.0,
    )
    (
        positions, factor_a, radii, factor_b, normals, color_features,
        sph_gauss_features, bandwidth_sharpness, lobe_axis,
    ) = opt_scene.pointcloud.get_data(normalized_lobe_axis=not cfg_train.normalize_lobe_axis)

    if profile_timing:
      start=torch.cuda.Event(enable_timing=True)
      end=torch.cuda.Event(enable_timing=True)
      start.record()
    global_scale = opt_scene.pointcloud.get_global_scale()
    image, ray_transmittance, ray_entropy = r_ox.RenderOptixFunction.apply(
        positions, radii, factor_b, normals, factor_a, color_features,
        sph_gauss_features, bandwidth_sharpness, lobe_axis, global_scale, settings,
    )
    gas = settings.gas
    gas_prim_count = current_prim_count
    #Each 100 iterations, print global scale
    if iter%100==0:
      print("global_scale: ", global_scale.item())
    if profile_timing:
      end.record()
      torch.cuda.synchronize()
      dict_time["forward"].append(start.elapsed_time(end))
      dict_time["time_to_prepare"].append(settings.dict_time["time_to_prepare"])
      dict_time["time_to_compute_rgb"].append(settings.dict_time["time_to_compute_rgb"])
      dict_time["time_to_render"].append(settings.dict_time["time_to_render"])

    image_mean=utilities.reduce_supersampling(viewpoint_cam.image_width,viewpoint_cam.image_height,image,supersampling)
    image_mean=image_mean.permute(2,0,1)
    loss_image = image_mean
    if use_neural_background:
      transmittance = utilities.reduce_supersampling(
        viewpoint_cam.image_width,
        viewpoint_cam.image_height,
        ray_transmittance[:, None].repeat(1, 3),
        supersampling,
      ).permute(2, 0, 1)[0]
      foreground_image = image_mean
      background_rgb = predict_neural_background(background_model, viewpoint_cam)
      image_mean = foreground_image + transmittance.unsqueeze(0) * background_rgb
      loss_image = image_mean
    Ll1 = l1_loss(loss_image, gt_image)
    mse = torch.mean((loss_image.detach() - gt_image.detach()) ** 2).clamp_min(1e-12)
    psnr_current = -10.0 * torch.log10(mse)

    # Paper, Eqs. 16–17: photometric term before regularization.
    lambda_ssim = 0.20
    train_loss = (1.0 - lambda_ssim) * Ll1 + lambda_ssim * (1.0 - ssim(loss_image, gt_image))
    write_live_metrics = live_metrics_interval > 0 and iter % live_metrics_interval == 0
    if lambda_entropy > 0.0 or write_live_metrics:
      entropy_loss = ray_entropy.mean()
    else:
      entropy_loss = ray_entropy.new_zeros(())
    if lambda_entropy > 0.0:
      train_loss += lambda_entropy * entropy_loss
    
    if hrbf_weights is None:
      reg_loss_a = factor_a.square().mean()
      reg_loss_b = factor_b.square().mean()
    else:
      reg_loss_a, reg_loss_b = hrbf_l2_terms(factor_a, factor_b, radii, normals)
    reg_loss_b_weighted = weight_b * reg_loss_b
    reg_loss_a_weighted = weight_a * reg_loss_a
    reg_loss = reg_loss_b_weighted + reg_loss_a_weighted

    if lambda_support_direction > 0.0:
      support_direction_loss = support_direction_consistency_loss(
        opt_scene.pointcloud.normals,
        sample_count=support_direction_sample_count,
        neighbor_window=support_direction_neighbor_window,
      )
      train_loss += lambda_support_direction * support_direction_loss




    
    train_loss += reg_loss
    if geometry_regularizer is not None:
      extra_loss = geometry_regularizer(
        opt_scene.pointcloud,
        iter,
        {
          "camera": viewpoint_cam,
          "cameras": opt_scene.getTrainCameras(config.scene.train_resolution_radii),
          "ray_transmittance": ray_transmittance,
          "hit_prim_idx": hit_prim_idx,
          "max_prim_slice": config.training.max_prim_slice,
          "supersampling": supersampling,
          "optix_context": ctx,
          "gas": gas,
        },
      )
      if extra_loss.ndim != 0:
        raise ValueError("Geometry regularizer must return a scalar tensor")
      if not torch.isfinite(extra_loss):
        raise FloatingPointError(
          f"Geometry regularizer returned a non-finite value at iteration {iter}"
        )
      train_loss += extra_loss
    loss_value = train_loss.item()
    l1_value = Ll1.item()
    reg_value = reg_loss.item()
    reg_a_value = reg_loss_a_weighted.item()
    reg_b_value = reg_loss_b_weighted.item()
    psnr_value = psnr_current.item()
    last_psnr_value = psnr_value

    loss.append(loss_value)

    if profile_timing:
      s_reference_backward=torch.cuda.Event(enable_timing=True)
      e_reference_backward=torch.cuda.Event(enable_timing=True)
      s_reference_backward.record()
    
    train_loss.backward()
    # opt_scene.pointcloud.check_nan_grad()
    
    if profile_timing:
      e_reference_backward.record()
      torch.cuda.synchronize()
      time_reference_backward=s_reference_backward.elapsed_time(e_reference_backward)
      dict_time["time_to_backward"].append(settings.dict_time["time_to_backward"])
      dict_time["autograd_backward"].append(time_reference_backward)
    
    if profile_timing:
      s_accumulate_gradient=torch.cuda.Event(enable_timing=True)
      e_accumulate_gradient=torch.cuda.Event(enable_timing=True)
      s_accumulate_gradient.record()
    if opt_scene.pointcloud.positions.grad is not None:
      opt_scene.pointcloud.accumulate_gradient(opt_scene.pointcloud.positions.grad,viewpoint_cam.camera_center)
      opt_scene.pointcloud.accumulate_gradient_gaussians_not_visible(opt_scene.pointcloud.positions.grad)
    if profile_timing:
      e_accumulate_gradient.record()
      torch.cuda.synchronize()
      dict_time["time_add_gradient"].append(s_accumulate_gradient.elapsed_time(e_accumulate_gradient))

    if iter%100==0:
      if profile_timing and dict_time["forward"]:
        tqdm.write(
          "[PROFILE] "
          f"iter={iter} "
          f"forward={np.mean(dict_time['forward']):.3f}ms "
          f"prepare={np.mean(dict_time['time_to_prepare']):.3f}ms "
          f"rgb={np.mean(dict_time['time_to_compute_rgb']):.3f}ms "
          f"render={np.mean(dict_time['time_to_render']):.3f}ms "
          f"backward={np.mean(dict_time['time_to_backward']):.3f}ms "
          f"autograd_backward={np.mean(dict_time['autograd_backward']):.3f}ms "
          f"accum_grad={np.mean(dict_time['time_add_gradient']):.3f}ms "
          f"gas_update={int(optix_gas_update)} "
          f"gas_rebuild_interval={optix_gas_rebuild_interval}"
        )
      dict_time["forward"]=[]
      dict_time["time_to_prepare"]=[]
      dict_time["time_to_compute_rgb"]=[]
      dict_time["time_to_render"]=[]
      dict_time["time_to_backward"]=[]
      dict_time["autograd_backward"]=[]
      dict_time["time_add_gradient"]=[]
      if save_debug_images or not quiet:
        plt.imsave("./image.png",image_mean.permute(1,2,0).cpu().detach().numpy().clip(0,1))
        plt.imsave("./gt_image.png",gt_image.permute(1,2,0).cpu().detach().numpy().clip(0,1))

      print("Loss: ",np.mean(loss))
      print("Global scale: ", opt_scene.pointcloud.get_global_scale().item())
      print("Mean factor a: ", torch.mean(opt_scene.pointcloud.get_factor_a()).item())
      print("Mean factor b: ", torch.mean(opt_scene.pointcloud.factor_b).item())
      loss=[]

    opt_scene.pointcloud.optim_managers.step()
    opt_scene.pointcloud.clamp_grown_radii()
    if background_optimizer is not None:
      background_optimizer.step()
    opt_scene.pointcloud.optim_managers.zero_grad()
    if background_optimizer is not None:
      background_optimizer.zero_grad(set_to_none=True)
    # with torch.no_grad():
    #   opt_scene.pointcloud.factor_a*=0.0

    opt_scene.pointcloud.optim_managers.save_lr()

    losses.append(loss_value)
    
    if iter%1000==0 and iter>0: 
      opt_scene.pointcloud.check_required_grad()
      if not quiet:
        tqdm.write(f"Number points : {len(opt_scene.pointcloud.positions)}")

    if (iter>0) and (iter%500==0):
      if checkpoint_interval > 0 and iter % checkpoint_interval == 0:
        save_training_model(iter)
      if not quiet:
        if (iter%1000==0):
          save_training_model(iter)
      opt_scene.pointcloud.reset_gradient_accum_gaussians_not_visible()
    
    # Older gradient-accumulation growing/densification strategy. This is kept as a
    # separate path so experiments can compare it with surface_growing below.
    if iter < cfg_train.densify_until_iter and iter>0:
      if iter > cfg_train.densify_from_iter and iter % cfg_train.densification_interval == 0:
        opt_scene.pointcloud.densify_and_prune(
          cfg_train.densify_grad_threshold,
          opt_scene.cameras_extent,
          cameras=opt_scene.getTrainCameras(),
          quiet=quiet,
          iteration=iter,
        )
        mempool.free_all_blocks()

    # Surface/ray growing strategy. The default "rendered" mode is closer to
    # Fast Dipole Sums: it uses the current rendered opacity and hit list to
    # place candidates on rays that actually accumulated surface mass. The older
    # geometric mode is kept for ablations and speed comparisons.
    if surface_growing_due:
        if surface_growing_strategy == "rendered":
          candidates_per_camera = [
            propose_rendered_surface_growing_points(
              opt_scene.pointcloud,
              viewpoint_cam,
              surface_growing_cfg,
              ray_transmittance,
              hit_prim_idx,
              config.training.max_prim_slice,
              supersampling=supersampling,
            )
          ]
          num_grow_cameras = int(getattr(surface_growing_cfg, "num_cameras", 1) or 1)
          if num_grow_cameras > 1:
            train_cameras = opt_scene.getTrainCameras(config.scene.train_resolution_radii)
            extra_cameras = random.sample(train_cameras, k=min(num_grow_cameras - 1, len(train_cameras)))
            with torch.no_grad():
              grow_positions = positions.detach()
              grow_radii = radii.detach()
              grow_factor_b = factor_b.detach()
              grow_normals = normals.detach()
              grow_factor_a = factor_a.detach()
              grow_color_features = color_features.detach()
              grow_sph_gauss_features = sph_gauss_features.detach()
              grow_bandwidth_sharpness = bandwidth_sharpness.detach()
              grow_lobe_axis = lobe_axis.detach()
              grow_global_scale = global_scale.detach()
              for grow_cam in extra_cameras:
                hit_prim_idx.fill(-1)
                grow_settings = r_ox.RenderOptixSettings(
                  ctx,
                  True,
                  gas,
                  program_grps_fwd,
                  pipeline_fwd,
                  program_grps_bwd,
                  pipeline_bwd,
                  grow_cam,
                  config.training.max_prim_slice,
                  opt_scene.pointcloud.num_sph_gauss,
                  iteration=iter,
                  jitter=config.training.jitter,
                  rnd_sample=config.training.rnd_sample,
                  supersampling=supersampling,
                  white_background=(config.scene.white_background and not use_neural_background),
                  hit_prim_idx=hit_prim_idx,
                  profile_timing=False,
                  check_grad_anomaly=False,
                  sync_launches=optix_sync_launches,
                  use_transmittance_grad=False,
                  use_entropy_grad=False,
                )
                _, grow_ray_transmittance, _ = r_ox.RenderOptixFunction.apply(
                  grow_positions,
                  grow_radii,
                  grow_factor_b,
                  grow_normals,
                  grow_factor_a,
                  grow_color_features,
                  grow_sph_gauss_features,
                  grow_bandwidth_sharpness,
                  grow_lobe_axis,
                  grow_global_scale,
                  grow_settings,
                )
                gas = grow_settings.gas
                candidates_per_camera.append(
                  propose_rendered_surface_growing_points(
                    opt_scene.pointcloud,
                    grow_cam,
                    surface_growing_cfg,
                    grow_ray_transmittance,
                    hit_prim_idx,
                    config.training.max_prim_slice,
                    supersampling=supersampling,
                  )
                )
          candidates_per_camera = [c for c in candidates_per_camera if c.numel() > 0]
          if candidates_per_camera:
            candidates = torch.cat(candidates_per_camera, dim=0)
          else:
            candidates = torch.empty((0, 3), dtype=opt_scene.pointcloud.positions.dtype, device=device)
        elif surface_growing_strategy in {"observation_anchors", "depth_gap_anchors"}:
          candidates = propose_observation_anchor_points(
            opt_scene.pointcloud,
            viewpoint_cam,
            surface_growing_cfg,
            image_mean.detach(),
            gt_image.detach(),
            ray_transmittance,
          )
          if surface_growing_strategy == "depth_gap_anchors" and len(candidates):
            if growing_root_finder is None:
              growing_root_finder = getattr(
                geometry_regularizer, "optix_root_finder", None
              )
              if growing_root_finder is None:
                from utils.optix_root_finder import OptixSlabRootFinder
                growing_root_finder = OptixSlabRootFinder(ctx)
            candidates = filter_anchors_by_first_surface_depth(
              opt_scene.pointcloud,
              viewpoint_cam,
              surface_growing_cfg,
              candidates,
              growing_root_finder,
              {"gas": gas, "max_prim_slice": config.training.max_prim_slice},
            )
        elif surface_growing_strategy == "cached_roots":
          # Reuse the verified OptiX roots already refreshed for the geometry
          # loss.  This avoids a second ray pass and, unlike projected support
          # centres, guarantees that candidates lie on the rendered HRBF zero
          # set.  The distance filter below still decides whether a root fills
          # a genuine support gap.
          cached_roots = getattr(geometry_regularizer, "roots", None)
          if cached_roots is None:
            candidates = torch.empty(
              (0, 3), dtype=opt_scene.pointcloud.positions.dtype, device=device
            )
          else:
            candidates = cached_roots.detach().clone()
        else:
          candidates = propose_surface_growing_points(opt_scene.pointcloud, viewpoint_cam, surface_growing_cfg)
        added = opt_scene.pointcloud.grow_points_from_surface_hits(
          candidates,
          distance_threshold=float(getattr(surface_growing_cfg, "distance_threshold", 0.03) or 0.03),
          max_distance_threshold=float(getattr(surface_growing_cfg, "max_distance_threshold", 0.2) or 0.2),
          iteration=iter,
          k_neighbors=int(getattr(surface_growing_cfg, "k_neighbors", 8) or 8),
          max_new_points=int(getattr(surface_growing_cfg, "max_new_points", 256) or 256),
          max_reference_points=int(getattr(surface_growing_cfg, "max_reference_points", 0) or 0),
          distance_chunk_size=int(getattr(surface_growing_cfg, "distance_chunk_size", 128) or 128),
          exact_recheck=bool(getattr(surface_growing_cfg, "exact_recheck", False)),
          initialization=str(getattr(surface_growing_cfg, "initialization", "interpolate")),
          zero_constraint_blend=float(getattr(surface_growing_cfg, "zero_constraint_blend", 1.0)),
          max_radius_growth_factor=float(getattr(surface_growing_cfg, "max_radius_growth_factor", 0.0)),
          quiet=quiet,
        )
        if added > 0:
          gas_prim_count = -1
    
    # Z-order curve reordering
    if iter%1000==0 and iter>0:
      reordering_index = opt_scene.pointcloud.reorder_zordercurve()
      if geometry_regularizer is not None and hasattr(
        geometry_regularizer, "on_pointcloud_reordered"
      ):
        geometry_regularizer.on_pointcloud_reordered(
          reordering_index, opt_scene.pointcloud
        )
      #Check that tensors require grad
      opt_scene.pointcloud.check_required_grad()
      
      
    # Unlock color features
    if cfg_train.unlock_color_features:     
      unlock_freq=cfg_train.unlock_freq
      if (iter>0) and (iter%unlock_freq==0)and iter<=(config.training.limit_degree_tot*unlock_freq):
        degree_unlock=iter//unlock_freq
        if degree_unlock<=config.training.limit_degree_sh:
          opt_scene.pointcloud.unlock_spherical_harmonics((degree_unlock+1)**2)
      
      if iter%unlock_freq==0 and iter<=(config.training.limit_degree_tot*unlock_freq):
        degree_unlock=iter//unlock_freq
        if degree_unlock>config.training.limit_degree_sh:
          opt_scene.pointcloud.unlock_spherical_gaussians(2*degree_unlock+1)

      if config.training.limit_degree_sh==-1:
        with torch.no_grad():
          #Ahnilate the effect of rgb colors
          opt_scene.pointcloud.rgb*=0.0

    #Force gaussian scale to be superior to log(0.006)
    with torch.no_grad():
      opt_scene.pointcloud.factor_b[opt_scene.pointcloud.factor_b<0]=0
      # opt_scene.pointcloud.factor_a[opt_scene.pointcloud.factor_a<0]=0
      if cfg_train.normalize_normal:
        opt_scene.pointcloud.normalize_normals()
      if opt_scene.pointcloud.num_sph_gauss>0 and cfg_train.normalize_lobe_axis:
        opt_scene.pointcloud.normalize_lobe_axis()
      if not quiet:
        if iter%1000==0:
          print("Min gaussian scale: ", torch.min(opt_scene.pointcloud.radii))
          print("Max gaussian scale: ", torch.max(opt_scene.pointcloud.radii))
      # opt_scene.pointcloud.radii[opt_scene.pointcloud.radii>0.1]=0.1

    ############################################################################################################
    ################################ Saving and testing part ##################################################
    ############################################################################################################
    if live_viewer_save_interval > 0 and iter > 0 and iter % live_viewer_save_interval == 0:
      save_training_model(iter)
      prune_live_checkpoints()

    if iter in monitor_iterations:
      save_training_model(iter)
      save_monitor_renders(iter)

    if write_live_metrics:
      _append_live_metrics(live_metrics_path, {
        "iteration": iter,
        "psnr": f"{psnr_value:.3f}",
        "loss": f"{loss_value:.6f}",
        "l1": f"{l1_value:.6f}",
        "reg": f"{reg_value:.6f}",
        "reg_a": f"{reg_a_value:.6f}",
        "reg_b": f"{reg_b_value:.6f}",
        "entropy": f"{entropy_loss.detach().item():.6f}",
        "num_points": len(opt_scene.pointcloud.positions),
        "global_scale": f"{opt_scene.pointcloud.get_global_scale().item():.6f}",
      })

    run_eval_this_iter = (not quiet and iter%1000==0) or (iter==config.training.n_iters-1 and not skip_final_eval)
    if run_eval_this_iter:
      #Save the model
      if not quiet:
        save_training_model(iter)

      if (iter==config.training.n_iters-1):
        end_time=time.time()
        training_time=end_time-start_time
        # opt_scene.pointcloud.save_model(iter,config.save.models)
      tqdm.write(f"[ITER]: {iter} Number points : {len(opt_scene.pointcloud.positions)}")

      ## Train
      PSNR_list_train_radii=[]
      for scale in config.scene.train_resolution_radii:
        PSNR_list_train,gt_images_list,images_list=test.inference(opt_scene.pointcloud,opt_scene.getTrainCameras([scale]),config.training.max_prim_slice,rnd_sample=config.training.rnd_sample,
                                                                  supersampling=(config.training.supersampling_x,config.training.supersampling_y), 
                                                                  white_background=(config.scene.white_background and not use_neural_background),
                                                                  hit_prim_idx=hit_prim_idx,
                                                                  background_model=background_model if use_neural_background else None,
                                                                  hard_support_3r=bool(getattr(config.training, "hard_gaussian_support_3r", True)))
        PSNR_list_train_radii.append(np.mean(PSNR_list_train))
        tqdm.write(f"[ITER]: {iter} \tPSNR Train scale {1.0/scale} (mean): {np.mean(PSNR_list_train):.3f}")
        if not quiet:
          tqdm.write(f"[ITER]: {iter} \tPSNR Train scale {1.0/scale} (min): {np.min(PSNR_list_train):.3f} \tIndex image {np.argmin(PSNR_list_train)}")
          tqdm.write(f"[ITER]: {iter} \tPSNR Train scale {1.0/scale} (max): {np.max(PSNR_list_train):.3f} \tIndex image {np.argmax(PSNR_list_train)}")
        for i in range(len(images_list)):
          plt.imsave(config.save.screenshots+"/train/"+"iter"+str(iter)+"scale"+str(1.0/scale)+"_"+str(i)+"_pred.png",images_list[i])
      
      ## Test
      if config.scene.eval:
        PSNR_list_test_radii=[]
        SSIM_list_test_radii=[]
        LPIPS_list_test_radii=[]
        for scale in config.scene.test_resolution_radii:
          PSNR_list_test,gt_images_list,images_list=test.inference(opt_scene.pointcloud,opt_scene.getTestCameras([scale]),config.training.max_prim_slice,
                                                                   rnd_sample=config.training.rnd_sample,supersampling=(config.training.supersampling_x,config.training.supersampling_y), 
                                                                   white_background=(config.scene.white_background and not use_neural_background),
                                                                   hit_prim_idx=hit_prim_idx,
                                                                   background_model=background_model if use_neural_background else None,
                                                                   hard_support_3r=bool(getattr(config.training, "hard_gaussian_support_3r", True)))
          PSNR_list_test_radii.append(np.mean(PSNR_list_test))
          ##
          SSIM_test,LPIPS_test=0,0
          for i in range(len(images_list)):
            permute_images=torch.tensor(images_list[i].transpose(2,0,1),dtype=torch.float32,device=device)[None,...]
            permute_gt_images=torch.tensor(gt_images_list[i].transpose(2,0,1),dtype=torch.float32,device=device)[None,...]
            SSIM_test+=ssim(permute_images, permute_gt_images).item()
            LPIPS_test+=lpips(permute_images, permute_gt_images, net_type='vgg').item()
          SSIM_list_test_radii.append(SSIM_test/len(images_list))
          LPIPS_list_test_radii.append(LPIPS_test/len(images_list))
          tqdm.write(f"[ITER]: {iter} \tSSIM Test scale {1.0/scale} (mean): {SSIM_test/len(images_list):.3f}")
          tqdm.write(f"[ITER]: {iter} \tLPIPS Test scale {1.0/scale} (mean): {LPIPS_test/len(images_list):.3f}")
          ##
          tqdm.write(f"[ITER]: {iter} \tPSNR Test scale {1.0/scale} (mean): {np.mean(PSNR_list_test):.3f}")
          if not quiet:
            tqdm.write(f"[ITER]: {iter} \tPSNR Test scale {1.0/scale} (min): {np.min(PSNR_list_test):.3f} \tIndex image {np.argmin(PSNR_list_test)}")
            tqdm.write(f"[ITER]: {iter} \tPSNR Test scale {1.0/scale} (max): {np.max(PSNR_list_test):.3f} \tIndex image {np.argmax(PSNR_list_test)}")
          for i in range(len(images_list)):
            plt.imsave(config.save.screenshots+"/test/"+"iter"+str(iter)+"scale"+str(1.0/scale)+"_"+str(i)+"_pred.png",images_list[i])

      #Save PSNR and SSIM in a file
      with open(config.save.metrics+'/PSNR_SSIM.txt', 'a') as f:
        f.write(config.scene.source_path+"\n")
        if (iter==config.training.n_iters-1):
          f.write("Training time: "+str(training_time)+"\n")
        f.write(" Iteration: "+str(iter)+"\n")
        f.write("Number points: "+ str(len(opt_scene.pointcloud.positions))+"\n")
        ##Train
        for i,scale in enumerate(config.scene.train_resolution_radii):
          f.write("PSNR Train scale "+str(1.0/scale)+" (mean): "+str(PSNR_list_train_radii[i])+"\n")
        mean_psnr_train.append(np.mean(PSNR_list_train_radii))
        ##Test
        if config.scene.eval:
          for i,scale in enumerate(config.scene.test_resolution_radii):
            f.write("PSNR Test scale "+str(1.0/scale)+" (mean): "+str(PSNR_list_test_radii[i])+"\n")
          ## SSIM and LPIPS
          for i,scale in enumerate(config.scene.test_resolution_radii):
            f.write("SSIM Test scale "+str(1.0/scale)+" (mean): "+str(SSIM_list_test_radii[i])+"\n")
            f.write("LPIPS Test scale "+str(1.0/scale)+" (mean): "+str(LPIPS_list_test_radii[i])+"\n")
          ##
          if len(config.scene.train_resolution_radii)>1:
            f.write("PSNR Train multiscale(mean): "+str(np.mean(PSNR_list_train_radii))+"\n")
          if len(config.scene.test_resolution_radii)>1:
            f.write("PSNR Test multiscale(mean): "+str(np.mean(PSNR_list_test_radii))+"\n")
          f.write("\n")
          mean_psnr_test.append(np.mean(PSNR_list_test_radii))
  ############################################################################################################

  config.training.optimization.position.init_lr = config.training.optimization.position.init_lr/float(opt_scene.cameras_extent)
  config.training.optimization.position.final_lr = config.training.optimization.position.final_lr/float(opt_scene.cameras_extent)
  opt_scene.pointcloud.background_payload = make_background_payload(background_model, background_optimizer)
  if configured_geometry_regularizer is not None:
    configured_geometry_regularizer.save_diagnostics(
      os.path.join(config.save.metrics, "geometry_regularization.json")
    )
    surface_roots.save_diagnostics(
      os.path.join(config.save.metrics, "surface_root_diagnostics.json")
    )
  if skip_final_eval and not mean_psnr_train and not mean_psnr_test:
    return last_psnr_value,opt_scene
  if config.scene.eval:
    return mean_psnr_test[-1],opt_scene
  else:
    return mean_psnr_train[-1],opt_scene
