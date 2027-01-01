import torch
import scripts.ply as ply
import numpy as np
import math
import sys
import time
import os
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from classes import optimizer
from simple_knn._C import distCUDAK
from utils.hrbf_init import closed_form_factors
from utils.optim_utils import define_optimizer_manager
from utils.reordering_utils import quantify_pos_min_max,morton_code
import open3d as o3d
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import lsqr

def gaussian_weight_and_grad_x(diff, radius):
    """
    Gaussian basis used by this renderer branch:
        K(x) = exp(-||x - center||^2 / (2 r^2)) / (2 pi).
    Returns K and dK/dx for a batch of target-center differences.
    """
    radius = np.maximum(radius, 1e-8)
    inv_radius = 1.0 / radius
    inv_radius2 = inv_radius * inv_radius
    weight = np.exp(-0.5 * np.sum(diff * diff, axis=-1) * inv_radius2) / (2.0 * np.pi)
    grad = -weight[:, None] * diff * inv_radius2[:, None]
    valid = weight > 0.0
    return weight, grad, valid

def hrbf_solve_gaussian_scalar_beta(
    points,
    normals,
    radii,
    k_neighbors=24,
    regularization=1e-4,
    value_weight=1.0,
    normal_weight=1.0,
    max_iter=200,
    atol=1e-6,
    btol=1e-6,
    factor_b_nonnegative=True,
    max_global_points=1000000,
    chunk_size=50000,
):
    """
    Sparse least-squares HRBF initialization matched to the current Gaussian renderer:

        F(x) = 0.5 + sum_j K_j(x) * (a_j + b_j <n_j, x-p_j> / r_j)

    It enforces F(p_i)=0 and grad F(p_i)=n_i in a regularized least-squares
    sense. The full Hermite beta_j vector is restricted to b_j*n_j because the
    renderer stores a scalar factor_b and a normal vector.
    """
    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    n = points.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    k_neighbors = int(max(1, min(k_neighbors, n)))
    if max_global_points is not None and n > int(max_global_points):
        return hrbf_solve_gaussian_scalar_beta_pointwise(
            points=points,
            normals=normals,
            radii=radii,
            k_neighbors=k_neighbors,
            regularization=regularization,
            value_weight=value_weight,
            normal_weight=normal_weight,
            factor_b_nonnegative=factor_b_nonnegative,
            chunk_size=chunk_size,
        )

    print(
        "Solving local HRBF gaussian init:",
        f"points={n}",
        f"k={k_neighbors}",
        f"regularization={regularization}",
    )

    nbrs = NearestNeighbors(n_neighbors=k_neighbors, algorithm="auto", n_jobs=-1)
    nbrs.fit(points)
    distances, indices = nbrs.kneighbors(points)

    target_ids = np.repeat(np.arange(n, dtype=np.int64), k_neighbors)
    center_ids = indices.reshape(-1).astype(np.int64)
    diffs = points[target_ids] - points[center_ids]
    center_radii = radii[center_ids]
    center_normals = normals[center_ids]

    weights, grad_weights, valid = gaussian_weight_and_grad_x(diffs, center_radii)
    if not np.any(valid):
        print("HRBF init found no valid bump overlaps; keeping random factor initialization.")
        return None, None

    target_ids = target_ids[valid]
    center_ids = center_ids[valid]
    diffs = diffs[valid]
    center_radii = np.maximum(center_radii[valid], 1e-8)
    center_normals = center_normals[valid]
    weights = weights[valid]
    grad_weights = grad_weights[valid]

    inv_radii = 1.0 / center_radii
    normal_dot_diff = np.sum(center_normals * diffs, axis=1)
    directional = normal_dot_diff * inv_radii
    n_edges = target_ids.shape[0]

    rows = []
    cols = []
    data = []

    value_rows = target_ids
    rows.append(value_rows)
    cols.append(center_ids)
    data.append(value_weight * weights)
    rows.append(value_rows)
    cols.append(n + center_ids)
    data.append(value_weight * weights * directional)

    for dim in range(3):
        grad_rows = n + 3 * target_ids + dim
        grad_weight_dim = grad_weights[:, dim]
        rows.append(grad_rows)
        cols.append(center_ids)
        data.append(normal_weight * grad_weight_dim)
        rows.append(grad_rows)
        cols.append(n + center_ids)
        data.append(
            normal_weight
            * (grad_weight_dim * directional + weights * center_normals[:, dim] * inv_radii)
        )

    row_idx = np.concatenate(rows)
    col_idx = np.concatenate(cols)
    values = np.concatenate(data)
    system = csr_matrix((values, (row_idx, col_idx)), shape=(4 * n, 2 * n), dtype=np.float64)

    rhs = np.zeros(4 * n, dtype=np.float64)
    rhs[:n] = -0.5 * value_weight
    rhs[n:].reshape(n, 3)[:] = normals * normal_weight

    solve_start = time.perf_counter()
    result = lsqr(
        system,
        rhs,
        damp=math.sqrt(max(float(regularization), 0.0)),
        atol=float(atol),
        btol=float(btol),
        iter_lim=int(max_iter),
        show=False,
    )
    solve_seconds = time.perf_counter() - solve_start
    solution = result[0]
    print(
        "HRBF init lsqr:",
        f"istop={result[1]}",
        f"iters={result[2]}",
        f"residual={result[3]:.6g}",
        f"solve_time={solve_seconds:.3f}s",
    )

    factor_a = solution[:n].astype(np.float32)
    factor_b = solution[n:].astype(np.float32)
    if factor_b_nonnegative:
        factor_b = np.maximum(factor_b, 0.0)
    return factor_a, factor_b

def hrbf_solve_gaussian_scalar_beta_pointwise(
    points,
    normals,
    radii,
    k_neighbors=24,
    regularization=1e-4,
    value_weight=1.0,
    normal_weight=1.0,
    factor_b_nonnegative=True,
    chunk_size=50000,
):
    """
    Memory-bounded HRBF initialization for very large point clouds.

    The global LSQR formulation couples all support coefficients and is too
    large for multi-million point scenes. This version keeps the same local
    Gaussian Hermite equations, but estimates each support's scalar (a, b)
    from its own k-neighborhood with a tiny ridge least-squares solve. Memory is
    O(chunk_size * k_neighbors), not O(num_points * k_neighbors) plus a global
    sparse system.
    """
    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    n = points.shape[0]
    k_neighbors = int(max(1, min(k_neighbors, n)))
    chunk_size = int(max(1, chunk_size))
    reg = max(float(regularization), 0.0)
    value_weight = float(value_weight)
    normal_weight = float(normal_weight)

    print(
        "Solving chunked pointwise HRBF gaussian init:",
        f"points={n}",
        f"k={k_neighbors}",
        f"regularization={regularization}",
        f"chunk_size={chunk_size}",
    )

    nbrs = NearestNeighbors(n_neighbors=k_neighbors, algorithm="auto", n_jobs=-1)
    nbrs.fit(points)
    factor_a = np.empty(n, dtype=np.float32)
    factor_b = np.empty(n, dtype=np.float32)
    solve_start = time.perf_counter()

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        centers = points[start:end]
        center_normals = normals[start:end]
        center_radii = np.maximum(radii[start:end], 1e-8)
        _, indices = nbrs.kneighbors(centers)

        neighbor_points = points[indices]
        neighbor_normals = normals[indices]
        diffs = neighbor_points - centers[:, None, :]

        weights, grad_weights, valid = gaussian_weight_and_grad_x(
            diffs.reshape(-1, 3),
            np.repeat(center_radii, k_neighbors),
        )
        weights = weights.reshape(end - start, k_neighbors)
        grad_weights = grad_weights.reshape(end - start, k_neighbors, 3)
        valid = valid.reshape(end - start, k_neighbors)

        inv_radii = 1.0 / center_radii
        normal_dot_diff = np.sum(center_normals[:, None, :] * diffs, axis=2)
        directional = normal_dot_diff * inv_radii[:, None]

        c0_value = value_weight * weights
        c1_value = value_weight * weights * directional
        rhs_value = -0.5 * value_weight

        a00 = np.sum(c0_value * c0_value * valid, axis=1)
        a01 = np.sum(c0_value * c1_value * valid, axis=1)
        a11 = np.sum(c1_value * c1_value * valid, axis=1)
        y0 = np.sum(c0_value * rhs_value * valid, axis=1)
        y1 = np.sum(c1_value * rhs_value * valid, axis=1)

        for dim in range(3):
            c0_grad = normal_weight * grad_weights[:, :, dim]
            c1_grad = normal_weight * (
                grad_weights[:, :, dim] * directional
                + weights * center_normals[:, None, dim] * inv_radii[:, None]
            )
            rhs_grad = normal_weight * neighbor_normals[:, :, dim]
            a00 += np.sum(c0_grad * c0_grad * valid, axis=1)
            a01 += np.sum(c0_grad * c1_grad * valid, axis=1)
            a11 += np.sum(c1_grad * c1_grad * valid, axis=1)
            y0 += np.sum(c0_grad * rhs_grad * valid, axis=1)
            y1 += np.sum(c1_grad * rhs_grad * valid, axis=1)

        a00 += reg
        a11 += reg
        det = a00 * a11 - a01 * a01
        safe = np.abs(det) > 1e-18
        chunk_a = np.full(end - start, -0.5, dtype=np.float64)
        chunk_b = np.zeros(end - start, dtype=np.float64)
        chunk_a[safe] = (y0[safe] * a11[safe] - y1[safe] * a01[safe]) / det[safe]
        chunk_b[safe] = (a00[safe] * y1[safe] - a01[safe] * y0[safe]) / det[safe]
        if factor_b_nonnegative:
            chunk_b = np.maximum(chunk_b, 0.0)
        factor_a[start:end] = chunk_a.astype(np.float32)
        factor_b[start:end] = chunk_b.astype(np.float32)

        if start == 0 or end == n or (start // chunk_size) % 10 == 0:
            print(f"  HRBF pointwise init chunk {end}/{n}", flush=True)

    print(f"Pointwise HRBF init solve_time={time.perf_counter() - solve_start:.3f}s")
    return factor_a, factor_b

def config_get(config, name, default):
  if config is None:
    return default
  if hasattr(config, name):
    return getattr(config, name)
  if hasattr(config, "get"):
    return config.get(name, default)
  return default

class PointCloud:
  """Point Cloud class.
    """
  def __init__(self, data_type,device):
    self.radiance_mode = "coupled"
    self.set_data_type(data_type)
    self.display_data_type()
    self.device=device

    self.positions=torch.empty(0)
    self.rgb=torch.empty(0)

    # self.harmonic_number = config.harmonic_number
    self.spherical_harmonics=torch.empty(0)
    self.factor_a=torch.empty(0)
    self.factor_b=torch.empty(0)
    self.radii=torch.empty(0)
    self.normals=torch.empty(0)
    self.xyz_gradient_accum_norm=torch.empty(0)
    self.num_accum=torch.empty(0)
    self.num_accum_gnv=torch.empty(0)
    self.grown_iterations=torch.empty(0, dtype=torch.long, device=device)
    self.grown_radius_caps=torch.empty(0, dtype=self.data_type, device=device)
    # Immutable geometry reservoir used by optional observation-driven growing.
    # It is deliberately not an optimizer parameter and is only populated for
    # point-cloud initializations that provide actual surface samples.
    self.initial_anchor_positions=None
    self.initial_anchor_view_ids=None
    self.initial_anchor_sample_indices=None

    # self.num_sph_gauss=config.num_sph_gauss
    self.sph_gauss_features=torch.empty(0)
    self.bandwidth_sharpness=torch.empty(0)
    self.lobe_axis=torch.empty(0)

    ###############################################################################################
  def set_data_type(self,data_type):
    if(data_type=="float32"):
      self.data_type=torch.float32
    elif(data_type=="float64"):
      self.data_type=torch.float64
    else:
      print("Error: data_type must be float32 or float64")
      sys.exit()

  def display_data_type(self):
    print("PointCloud: data type: ",self.data_type)
    return

  def  init_cloud_attributes(self,config):
    """ Initialize the attributes of the pointcloud
    Parameters:
    -----------
    init_params: dict
      Dictionary containing the attributes of the pointcloud

    """
    self.radiance_mode = config_get(config, "radiance_mode", "coupled")
    type=config.init_method
    if type=="ply":
        cfg=config.ply
        self.load_from_ply(
          cfg.ply_path,
          cfg.sh_nb,
          cfg.sg_nb,
          cfg.global_scale,
          cfg.bounding_sphere,
          config_get(cfg, "initial_radius_scale", 1.0),
          config_get(cfg, "initial_radius_neighbors", 3),
          config_get(cfg, "init_solver", "random"),
          config_get(cfg, "hrbf_init", None),
          config_get(cfg, "max_points", 5000000),
          initial_radius_mode=config_get(cfg, "initial_radius_mode", "rms"),
          closed_form_eta=config_get(cfg, "closed_form_eta", None),
        )
    elif type=="rg_ply":
        cfg=config.rg_ply
        self.load_from_rg_ply(cfg.path)
    elif type=="pth":
        cfg=config.pth
        self.init_from_pth(cfg.iter,cfg.model_folder)
    else:
        raise ValueError("Unknown type of pointcloud")

  def init_from_pth(self,iter,model_folder):
    """ Initialize the attributes of the pointcloud from a pth file

    Parameters:
    -----------
    iter: int
        Iteration of the model to load
    model_folder: str
        Folder containing the model

    """
    self.restore_model(iter,model_folder)

  def setup_optimizers(self,optimizer_dict):
    self.optim_managers=optimizer.OptimizerManagerDict(optimizer_dict)

  @torch.no_grad()
  def ensure_grown_iterations(self):
    if len(self.grown_iterations) != len(self.positions):
      self.grown_iterations = torch.zeros(len(self.positions), dtype=torch.long, device=device)
    if len(self.grown_radius_caps) != len(self.positions):
      self.grown_radius_caps = torch.full_like(self.radii, float("inf"))

  @torch.no_grad()
  def clamp_grown_radii(self):
    if len(self.grown_radius_caps) == len(self.radii):
      self.radii.copy_(torch.minimum(self.radii, self.grown_radius_caps))

  def load_from_rg_ply(self,name):
    """Load trained HRBF primitives from an exported PLY file."""
    print("Loading trained HRBF model from PLY:", name)
    pointcloud= ply.read_ply(name)
    # Check if the pointcloud has an x,y,z field
    fields=pointcloud.dtype.names
    if 'x' in fields and 'y' in fields and 'z' in fields:
      points = np.vstack((pointcloud['x'], pointcloud['y'], pointcloud['z'])).T
      size_pointcloud=points.shape[0]
    else:
      print("No x,y,z coordinates in the pointcloud")
      sys.exit(0)
    # Check if the pointcloud has a factor_a field
    if 'factor_a' in fields:
      factor_a = pointcloud['factor_a']
      self.factor_a=torch.tensor(factor_a,device=device,dtype=self.data_type).contiguous().requires_grad_(True)
    else:
      print("Missing factor_a in PLY, using zeros")
      self.factor_a=torch.zeros((size_pointcloud),dtype=self.data_type,device=device,requires_grad=True)
    if 'factor_b' in fields:
      factor_b = pointcloud['factor_b']
      self.factor_b=torch.tensor(factor_b,device=device,dtype=self.data_type).contiguous().requires_grad_(True)
    else:
      print("Missing factor_b in PLY, using zeros")
      self.factor_b=torch.zeros((size_pointcloud),dtype=self.data_type,device=device,requires_grad=True)
    # Check if the pointcloud has a normal field
    if 'nx' in fields and 'ny' in fields and 'nz' in fields:
      normals = np.vstack((pointcloud['nx'], pointcloud['ny'], pointcloud['nz'])).T
    else:
      print("No normal field in the pointcloud")
      exit(0)
    self.positions=torch.from_numpy(points).type(torch.float32).to(device).contiguous().requires_grad_(True)
    self.normals=torch.from_numpy(normals).type(torch.float32).to(device).contiguous().requires_grad_(True)
    # Check if the pointcloud has sh0r,sh0g,sh0b,...,shnr,shng,shnb and spherical gaussian features
    n_sh = 0
    while all(f"sh{n_sh}{c}" in fields for c in "rgb"):
      n_sh += 1
    if not n_sh:
      raise ValueError("Missing sh0 RGB coefficients in PLY")
    n_sg = 0
    while all(f"sg{n_sg}{c}" in fields for c in "rgb"):
      n_sg += 1
    self.harmonic_number=n_sh
    self.num_sph_gauss=n_sg
    spherical_harmonics = np.zeros((size_pointcloud,3,n_sh))
    sph_gauss_features = np.zeros((size_pointcloud,3,n_sg))
    bandwidth_sharpness = np.zeros((size_pointcloud,n_sg))
    lobe_axis = np.zeros((size_pointcloud,n_sg,3))
    for i in range(n_sh):
      name_r="sh"+str(i)+"r"
      name_g="sh"+str(i)+"g"
      name_b="sh"+str(i)+"b"
      spherical_harmonics[:,:,i]=np.vstack((pointcloud[name_r], pointcloud[name_g], pointcloud[name_b])).T
    for i in range(n_sg):
      name_r,name_g,name_b="sg"+str(i)+"r","sg"+str(i)+"g","sg"+str(i)+"b"
      name_lx,name_ly,name_lz="lobe_"+str(i)+"x","lobe_"+str(i)+"y","lobe_"+str(i)+"z"
      name_bs="bandwidth_sharpness"+str(i)
      sph_gauss_features[:,:,i]=np.vstack((pointcloud[name_r], pointcloud[name_g], pointcloud[name_b])).T
      lobe_axis[:,i,:]=np.vstack((pointcloud[name_lx], pointcloud[name_ly], pointcloud[name_lz])).T
      bandwidth_sharpness[:,i]=pointcloud[name_bs]
    self.rgb=torch.tensor(spherical_harmonics[:,:,0],device=device,dtype=self.data_type).contiguous().requires_grad_(True)
    self.spherical_harmonics=torch.tensor(spherical_harmonics[:,:,1:],requires_grad=True,device=device,dtype=self.data_type)
    self.sph_gauss_features=torch.tensor(sph_gauss_features,requires_grad=True,device=device,dtype=self.data_type)
    self.bandwidth_sharpness=torch.tensor(bandwidth_sharpness,requires_grad=True,device=device,dtype=self.data_type)
    self.lobe_axis=torch.tensor(lobe_axis,requires_grad=True,device=device,dtype=self.data_type)

    if 'sx' in fields:
      radii = pointcloud['sx']
      if not np.all(np.isfinite(radii) & (radii > 0)):
        raise ValueError("PLY radii must be finite and positive")
      log_radii = np.log(radii)
    elif 's' in fields:
      log_radii = pointcloud['s']  # Legacy PLY files already store log radii.
    else:
      raise ValueError("Missing radius field in PLY (sx or s)")
    self.radii = torch.tensor(log_radii, device=device, dtype=self.data_type, requires_grad=True)
    scale = pointcloud['global_scale'][0] if 'global_scale' in fields else 0.0
    self.global_scale = torch.tensor(scale, device=device, dtype=self.data_type, requires_grad=True)

    self.xyz_gradient_accum_norm=torch.zeros(len(self.positions),dtype=self.data_type,device=device)
    self.num_accum=torch.zeros(len(self.positions),dtype=self.data_type,device=device)
    self.num_accum_gnv=torch.zeros(len(self.positions),dtype=self.data_type,device=device)


  def load_from_ply(
      self, name, sh_nb, sg_nb, global_scale, bounding_sphere,
      initial_radius_scale=1.0, initial_radius_neighbors=3,
      init_solver="random", hrbf_init=None, max_points=5000000, *,
      initial_radius_mode="rms", closed_form_eta=None,
  ):
    """Initialize HRBF primitives from a PLY point cloud, choosing radii before coefficients."""
    print("Loading pointcloud from ply file:",name)
    self.harmonic_number=sh_nb
    self.num_sph_gauss=sg_nb
    pointcloud= ply.read_ply(name)

    point_cloud = o3d.io.read_point_cloud(name)
    point_cloud.remove_duplicated_points()
    points = np.array(point_cloud.points)
    if not point_cloud.has_normals():
        print("No normals in the pointcloud, estimating normals")
        point_cloud.estimate_normals()
        point_cloud.orient_normals_consistent_tangent_plane(10)
    print(f'total points: {len(np.array(point_cloud.points))}')
  
    if bounding_sphere > 0:
        points_norm = np.linalg.norm(points, axis=-1)
        inside_sphere = np.where(points_norm < bounding_sphere)[0].tolist()
        point_cloud = point_cloud.select_by_index(inside_sphere)
     
    num_points=int(max_points) if max_points is not None else 0

    n_loaded_points = np.array(point_cloud.points).shape[0]
    sampling_rate=max(1,math.ceil(n_loaded_points/num_points)) if num_points > 0 else 1
    print(f'points before downsampling: {len(np.array(point_cloud.points))}')
    point_cloud=point_cloud.uniform_down_sample(sampling_rate)
    if sampling_rate > 1:
      print(f"PLY max points: {num_points}, uniform downsample rate: {sampling_rate}")
    print(f'points after downsampling: {len(np.array(point_cloud.points))}')

    distances = np.linalg.norm(np.array(point_cloud.points), axis=1)*3
    max_distance = np.max(distances)
    print(f'max distance from origin: {max_distance}')

    # Background shell disabled by default.
    #
    # This used to add 1M trainable points on a large enclosing sphere. It can
    # help fill empty rays, but it also creates background geometry that may leak
    # into the extracted surface. Prefer the neural background in scripts/train.py
    # when the image background needs to be modeled.

    point_cloud.normalize_normals()
    normals = np.array(point_cloud.normals)
    points = np.array(point_cloud.points)
    colors = np.array(point_cloud.colors)
    
    self.positions=torch.from_numpy(points).type(torch.float32).to(device)
    self.positions=self.positions.contiguous()
    self.positions.requires_grad_(True)
    self.initial_anchor_positions=self.positions.detach().clone()

    self.normals=torch.from_numpy(normals).type(torch.float32).to(device)
    self.normals=self.normals.contiguous()
    self.normals.requires_grad_(True)

    size_pointcloud=points.shape[0]
    spherical_harmonics = np.zeros((size_pointcloud,3,self.harmonic_number-1))
    colors=colors-0.5
    self.rgb=torch.tensor(colors*2*np.sqrt(np.pi),device=device,dtype=self.data_type).contiguous().requires_grad_(True)
    self.spherical_harmonics=torch.tensor(spherical_harmonics,requires_grad=True,device=device,dtype=self.data_type)
  
    self.sph_gauss_features=torch.zeros((size_pointcloud,3,self.num_sph_gauss),dtype=self.data_type,device=device,requires_grad=True)
    self.bandwidth_sharpness=torch.zeros((size_pointcloud,self.num_sph_gauss),dtype=self.data_type,device=device,requires_grad=True)
    self.lobe_axis=torch.zeros((size_pointcloud,self.num_sph_gauss,3),dtype=self.data_type,device=device,requires_grad=True)

    k = initial_radius_neighbors
    if initial_radius_mode == "rms":
      dist2 = distCUDAK(self.positions, k)
    elif initial_radius_mode == "kth":
      # Paper, Sec. 5.2: distance to the K-th nearest neighbor (squared here).
      dist2 = distCUDAK(self.positions, k, kth=True)
    else:
      raise ValueError(f"Unknown initial_radius_mode: {initial_radius_mode}")
    dist2 = torch.clamp_min(dist2, 1e-7)
    print(f"Initial radius: {initial_radius_mode}, k={k}")
    initial_radius_scale = float(initial_radius_scale)
    if initial_radius_scale <= 0.0:
      raise ValueError("initial_radius_scale must be positive")
    radii = torch.sqrt(dist2) * initial_radius_scale
    self.radii = torch.log(radii)
    if initial_radius_scale != 1.0:
      print(f"Initial radius scale: {initial_radius_scale}")

    if init_solver == "closed_form":
      a, b = closed_form_factors(radii, closed_form_eta)
      a = torch.full_like(radii, a, dtype=self.data_type)
    elif init_solver in {"random", "local_hrbf"}:
      # Preserve the seeded draws and fallback used by the local solver.
      a = np.random.normal(0.0, 0.1, size_pointcloud) - 0.5
      b = np.abs(np.random.normal(0.0, 0.1, size_pointcloud))
    else:
      raise ValueError(f"Unknown pointcloud.ply.init_solver: {init_solver}")

    if init_solver == "local_hrbf":
      solved_factor_a, solved_factor_b = hrbf_solve_gaussian_scalar_beta(
        points=points,
        normals=normals,
        radii=torch.exp(self.radii).detach().cpu().numpy(),
        k_neighbors=config_get(hrbf_init, "k_neighbors", 24),
        regularization=config_get(hrbf_init, "regularization", 1e-4),
        value_weight=config_get(hrbf_init, "value_weight", 1.0),
        normal_weight=config_get(hrbf_init, "normal_weight", 1.0),
        max_iter=config_get(hrbf_init, "max_iter", 200),
        atol=config_get(hrbf_init, "atol", 1e-6),
        btol=config_get(hrbf_init, "btol", 1e-6),
        factor_b_nonnegative=config_get(hrbf_init, "factor_b_nonnegative", True),
        max_global_points=config_get(hrbf_init, "max_global_points", 1000000),
        chunk_size=config_get(hrbf_init, "chunk_size", 50000),
      )
      if solved_factor_a is not None:
        a, b = solved_factor_a, solved_factor_b
        print(f"Applied local HRBF initialization: mean factor_a={a.mean():.6g}, mean factor_b={b.mean():.6g}")

    self.factor_a = torch.as_tensor(a, device=device, dtype=self.data_type).contiguous().requires_grad_(True)
    self.factor_b = torch.as_tensor(b, device=device, dtype=self.data_type).contiguous().requires_grad_(True)
    self.radii.contiguous().requires_grad_(True)
    
    self.xyz_gradient_accum_norm=torch.zeros(len(self.positions),dtype=self.data_type,device=device)
    self.num_accum=torch.zeros(len(self.positions),dtype=self.data_type,device=device)
    self.num_accum_gnv=torch.zeros(len(self.positions),dtype=self.data_type,device=device)

    self.global_scale=torch.tensor(global_scale,dtype=self.data_type,device=device, requires_grad=True)

  def prune_points(self,mask):
    "Delete points if they are in the mask"
    print("Points to prune:", mask.sum().item())
    mask = ~mask
    with torch.no_grad():
      dict_pruned_tensors=self.optim_managers._prune_optimizers(mask)
      self.positions=dict_pruned_tensors["xyz"]
      self.rgb=dict_pruned_tensors["rgb"]
      self.spherical_harmonics=dict_pruned_tensors["sh"]
      self.radii=dict_pruned_tensors["radii"]
      self.normals=dict_pruned_tensors["normals"]
      # self.factor_a=dict_pruned_tensors["factor_a"]
      self.factor_a=dict_pruned_tensors["factor_a"]
      self.factor_b=dict_pruned_tensors["factor_b"]
      self.sph_gauss_features=dict_pruned_tensors["sph_gauss_features"]
      self.bandwidth_sharpness=dict_pruned_tensors["bandwidth_sharpness"]
      self.lobe_axis=dict_pruned_tensors["lobe_axis"]

      self.grown_iterations=(
        self.grown_iterations[mask]
        if len(self.grown_iterations) == len(mask)
        else torch.zeros(len(self.positions), dtype=torch.long, device=device)
      )
      self.grown_radius_caps=(
        self.grown_radius_caps[mask]
        if len(self.grown_radius_caps) == len(mask)
        else torch.full_like(self.radii, float("inf"))
      )
      self.xyz_gradient_accum_norm=self.xyz_gradient_accum_norm[mask]
      self.num_accum=self.num_accum[mask]
      self.num_accum_gnv=self.num_accum_gnv[mask]

  @torch.no_grad()
  def unlock_spherical_harmonics(self,n_sh):
    """
      Fix n_sh spherical harmonics coefficients to the pointcloud
    """
    print("Unlock spherical harmonics: ",n_sh)
    self.harmonic_number=n_sh
    actual_n_sh=self.spherical_harmonics.shape[2]
    #dict_tensor=self.optim_managers._cat_tensors({"sh":1e-6*torch.randn((len(self.positions),3,n_sh-actual_n_sh-1),dtype=torch.float32,device=device)},dim=2)
    dict_tensor=self.optim_managers._cat_tensors({"sh":0.0*torch.randn((len(self.positions),3,n_sh-actual_n_sh-1),dtype=torch.float32,device=device)},dim=2)
    self.spherical_harmonics=dict_tensor["sh"]

  @torch.no_grad()
  def unlock_spherical_gaussians(self,n_sph_gauss):
    """
      Fix n_sph_gauss spherical gaussians to the pointcloud
    """
    print("Unlock spherical gaussians: ",n_sph_gauss)
    dict_tensor=self.optim_managers._cat_tensors({"sph_gauss_features":torch.zeros((len(self.positions),3,n_sph_gauss),dtype=torch.float32,device=device)},dim=2)
    self.sph_gauss_features=dict_tensor["sph_gauss_features"]
    dict_tensor=self.optim_managers._cat_tensors({"bandwidth_sharpness":torch.zeros((len(self.positions),n_sph_gauss),dtype=torch.float32,device=device)},dim=1)
    self.bandwidth_sharpness=dict_tensor["bandwidth_sharpness"]
    dict_tensor=self.optim_managers._cat_tensors({"lobe_axis":torch.randn((len(self.positions),n_sph_gauss,3),dtype=torch.float32,device=device)},dim=1)
    self.lobe_axis=dict_tensor["lobe_axis"]
    self.num_sph_gauss+=n_sph_gauss

  @torch.no_grad()
  def accumulate_gradient(self,grad,cam_origin):
    dists_cam_gauss= torch.norm(self.positions-cam_origin[None,:],dim=1)
    #Renormalize gradient
    self.xyz_gradient_accum_norm += torch.norm(grad,dim=1)*(dists_cam_gauss)
    self.num_accum += torch.where(torch.norm(grad,dim=1)>0,1.0,0.0)

  @torch.no_grad()
  def accumulate_gradient_gaussians_not_visible(self,grad):
    self.num_accum_gnv += torch.where(torch.norm(grad,dim=1)>0,1.0,0.0)

  @torch.no_grad()
  def reset_gradient_accum(self):
    self.xyz_gradient_accum_norm=torch.zeros(len(self.positions),dtype=self.data_type,device=device)
    self.num_accum=torch.zeros(len(self.positions),dtype=self.data_type,device=device)

  @torch.no_grad()
  def reset_gradient_accum_gaussians_not_visible(self):
    self.num_accum_gnv=torch.zeros(len(self.positions),dtype=self.data_type,device=device)

  def delete_gaussians_not_seen(self):
    with torch.no_grad():
      keep_points=self.num_accum_gnv>0
      dict_pruned_tensors=self.optim_managers._prune_optimizers(keep_points)
      self.positions=dict_pruned_tensors["xyz"]
      self.rgb=dict_pruned_tensors["rgb"]
      self.spherical_harmonics=dict_pruned_tensors["sh"]
      self.factor_a=dict_pruned_tensors["factor_a"]
      self.factor_b=dict_pruned_tensors["factor_b"]
      self.radii=dict_pruned_tensors["radii"]
      self.normals=dict_pruned_tensors["normals"]
      self.xyz_gradient_accum_norm=self.xyz_gradient_accum_norm[keep_points]
      self.num_accum=self.num_accum[keep_points]
      self.num_accum_gnv=self.num_accum_gnv[keep_points]
      self.grown_iterations=(
        self.grown_iterations[keep_points]
        if len(self.grown_iterations) == len(keep_points)
        else torch.zeros(len(self.positions), dtype=torch.long, device=device)
      )
      self.grown_radius_caps=(
        self.grown_radius_caps[keep_points]
        if len(self.grown_radius_caps) == len(keep_points)
        else torch.full_like(self.radii, float("inf"))
      )

      self.sph_gauss_features=dict_pruned_tensors["sph_gauss_features"]
      self.bandwidth_sharpness=dict_pruned_tensors["bandwidth_sharpness"]
      self.lobe_axis=dict_pruned_tensors["lobe_axis"]

  def get_color_features(self):
    return torch.cat([self.rgb[:,:,None],self.spherical_harmonics],dim=2)

  def get_factor_a(self):
    return self.factor_a
  
  def get_factor_b(self):
    return self.factor_b

  def get_global_scale(self):
    """Map the learned log-scale to a global scale between 0 and 20."""
    s = torch.exp(self.global_scale)
    return 20 * s / (10 + s)

  def get_global_scale_inv(self):
    s=torch.exp(+self.global_scale)
    return (10+s)/(20*s)


  def get_scale(self):
    """Return the HRBF radii stored in log space as positive lengths."""
    radii = torch.exp(self.radii)
    return radii

  def get_inv_scale(self):
    return torch.exp(-self.radii)

  def get_normalized_normal(self):
    return self.normals/torch.norm(self.normals,dim=1)[:,None]

  @torch.no_grad()
  def normalize_normals(self):
    norm=torch.norm(self.normals,dim=1)
    self.normals[norm==0]= torch.tensor([1.0,0.0,0.0],dtype=self.data_type,device=device,requires_grad=True)
    self.normals/=torch.norm(self.normals,dim=1)[:,None]

  def get_beta(self):
    """Form each beta vector by scaling its normal by the scalar factor b."""
    beta = self.factor_b[:, None] * self.normals
    return beta

  def get_normalized_lobe_axis(self):
    #lobe axis is unnormalized vector
    norm=torch.norm(self.lobe_axis,dim=2)
    with torch.no_grad():
      self.lobe_axis[norm==0]= torch.tensor([0.0,0.0,1.0],dtype=self.data_type,device=device,requires_grad=True)
    unit_lobe_axis= self.lobe_axis/torch.norm(self.lobe_axis,dim=2)[:,:,None]
    return unit_lobe_axis

  @torch.no_grad()
  def normalize_lobe_axis(self):
    norm=torch.norm(self.lobe_axis,dim=2)
    self.lobe_axis[norm==0]= torch.tensor([0.0,0.0,1.0],dtype=self.data_type,device=device,requires_grad=True)
    self.lobe_axis/=torch.norm(self.lobe_axis,dim=2)[:,:,None]

  def get_bandwidth_sharpness(self):
    return torch.nn.functional.softplus(self.bandwidth_sharpness)

  def get_data(self, normalized_lobe_axis=True):
    """Return geometry and appearance tensors for rendering, optionally normalizing SG axes."""
    if normalized_lobe_axis:
      lobe_axis = self.get_normalized_lobe_axis()
    else:
      lobe_axis = self.lobe_axis
    return (
        self.positions, self.get_factor_a(), self.get_scale(), self.get_factor_b(),
        self.normals, self.get_color_features(), self.sph_gauss_features,
        self.get_bandwidth_sharpness(), lobe_axis,
    )

  def check_nan_grad(self):
        # Check if there are nan values
    if torch.sum(torch.isnan(self.positions.grad))>0:
      print("There are nan values in the gradients of the positions")
      exit(0)
    if torch.sum(torch.isnan(self.factor_a.grad))>0:
      print("There are nan values in the gradients of the factor_a")
      exit(0)
    if torch.sum(torch.isnan(self.factor_b.grad))>0:  
      print("There are nan values in the gradients of the factor_b")
      exit(0)
    if torch.sum(torch.isnan(self.radii.grad))>0:
      print("There are nan values in the gradients of the radii")
      exit(0)
    if torch.sum(torch.isnan(self.normals.grad))>0:
      print("There are nan values in the gradients of the normals")
      exit(0)
    if torch.sum(torch.isnan(self.rgb.grad))>0:
      print("There are nan values in the gradients of the rgb")
      exit(0)
    if torch.sum(torch.isnan(self.spherical_harmonics.grad))>0:
      print("There are nan values in the gradients of the spherical harmonics")
      exit(0)
    if torch.sum(torch.isnan(self.sph_gauss_features.grad))>0:
      print("There are nan values in the gradients of the sph_gauss_features")
      exit(0)
    if torch.sum(torch.isnan(self.bandwidth_sharpness.grad))>0:
      print("There are nan values in the gradients of the bandwidth_sharpness")
      exit(0)
    if torch.sum(torch.isnan(self.lobe_axis.grad))>0:
      print("There are nan values in the gradients of the lobe_axis")
      exit(0)

  def check_required_grad(self):
    if not self.positions.requires_grad:
      print("self.positions.requires_grad: ",self.positions.requires_grad)
      exit(0)
    if not self.factor_a.requires_grad:
      print("self.factor_a.requires_grad: ",self.factor_a.requires_grad)
      exit(0)
    if not self.factor_b.requires_grad:
      print("self.factor_b.requires_grad: ",self.factor_b.requires_grad)
      exit(0)
    if not self.rgb.requires_grad:
      print("self.rgb.requires_grad: ",self.rgb.requires_grad)
      exit(0)
    if not self.spherical_harmonics.requires_grad:
      print("self.spherical_harmonics.requires_grad: ",self.spherical_harmonics.requires_grad)
      exit(0)
    if not self.radii.requires_grad:
      print("self.radii.requires_grad: ",self.radii.requires_grad)
      exit(0)
    if not self.normals.requires_grad:
      print("self.normals.requires_grad: ",self.normals.requires_grad)
      exit(0)
    if not self.sph_gauss_features.requires_grad:
      print("self.sph_gauss_features.requires_grad: ",self.sph_gauss_features.requires_grad)
      exit(0)
    if not self.bandwidth_sharpness.requires_grad:
      print("self.bandwidth_sharpness.requires_grad: ",self.bandwidth_sharpness.requires_grad)
      exit(0)
    if not self.lobe_axis.requires_grad:
      print("self.lobe_axis.requires_grad: ",self.lobe_axis.requires_grad)
      exit(0)

  def save_model(self,iteration,save_folder,background_payload=None):
    print("Saving model at iteration ",iteration)
    if background_payload is None:
      background_payload = getattr(self, "background_payload", None)
    data=(self.harmonic_number,
    self.positions,
    self.rgb,
    self.spherical_harmonics,
    self.factor_a,
    self.factor_b,
    self.radii,
    self.normals,
    self.sph_gauss_features,
    self.bandwidth_sharpness,
    self.lobe_axis,
    self.num_sph_gauss,
    self.xyz_gradient_accum_norm,
    self.num_accum,
    self.global_scale,
    self.optim_managers.get_state_dict(),
    iteration,
    background_payload,
    self.grown_iterations,
    self.grown_radius_caps,
    self.radiance_mode)
    checkpoint_path = os.path.join(save_folder, "chkpnt" + str(iteration) + ".pth")
    temporary_path = checkpoint_path + ".tmp"
    torch.save(data, temporary_path)
    os.replace(temporary_path, checkpoint_path)

  def restore_model(self,iteration,checkpoint_folder,config_opti=None):
    print("Restoring model at iteration ",iteration)
    data=torch.load(checkpoint_folder + "/chkpnt" + str(iteration) + ".pth",weights_only=False)
    self.harmonic_number=data[0]
    self.positions=data[1]
    self.rgb=data[2]
    self.spherical_harmonics=data[3]
    # self.factor_a=data[4]
    self.factor_a=data[4]
    self.factor_b=data[5]
    self.radii=data[6]
    self.normals=data[7]
    self.sph_gauss_features=data[8]
    self.bandwidth_sharpness=data[9]
    self.lobe_axis=data[10]
    self.num_sph_gauss=data[11]
    self.xyz_gradient_accum_norm=data[12]
    self.num_accum=data[13]
    self.global_scale=data[14]
    self.radiance_mode = data[20] if len(data) > 20 else "coupled"
    self.background_payload = data[17] if len(data) > 17 else None
    self.grown_iterations = data[18] if len(data) > 18 else torch.zeros(len(self.positions), dtype=torch.long, device=device)
    self.grown_radius_caps = data[19] if len(data) > 19 else torch.full_like(self.radii, float("inf"))
    self.num_accum_gnv=torch.zeros(len(self.positions),dtype=self.data_type,device=device)
    if config_opti is not None:
      [optim_manag_positions,optim_manag_rgb,optim_manag_spherical_harmonics,optim_manag_factor_a,optim_manag_factor_b,optim_manag_global_scale,optim_manag_radii,optim_manag_normals,optim_manag_sph_gauss_features,optim_manag_bandwidth_sharpness,optim_manag_lobe_axis]=define_optimizer_manager(config_opti,self,[],[],[],[],[],[],[],[],[],[],[])
      self.setup_optimizers({"xyz":optim_manag_positions,"rgb":optim_manag_rgb,"sh":optim_manag_spherical_harmonics,
                             "factor_a":optim_manag_factor_a, "factor_b":optim_manag_factor_b,
                             "global_scale":optim_manag_global_scale,
                              "radii":optim_manag_radii,"normals":optim_manag_normals,
                              "sph_gauss_features":optim_manag_sph_gauss_features,
                              "bandwidth_sharpness":optim_manag_bandwidth_sharpness,
                              "lobe_axis":optim_manag_lobe_axis})
      self.optim_managers.load_state_dict(data[15])
    return data[16]

  def check_contiguous(self):
    try :
      assert self.positions.is_contiguous()
      assert self.rgb.is_contiguous()
      assert self.spherical_harmonics.is_contiguous()
      # assert self.factor_a.is_contiguous()
      assert self.factor_a.is_contiguous()
      assert self.factor_b.is_contiguous()
      assert self.radii.is_contiguous()
      assert self.normals.is_contiguous()
      assert self.xyz_gradient_accum_norm.is_contiguous()
      assert self.num_accum.is_contiguous()
      assert self.sph_gauss_features.is_contiguous()
      assert self.bandwidth_sharpness.is_contiguous()
      assert self.lobe_axis.is_contiguous()
    except:
      print("Not contiguous")
      print("Which:")
      if not self.positions.is_contiguous():
        print("self.positions")
      if not self.rgb.is_contiguous():
        print("self.rgb")
      if not self.spherical_harmonics.is_contiguous():
        print("self.spherical_harmonics")
      if not self.factor_a.is_contiguous():
        print("self.factor_a")
      if not self.factor_b.is_contiguous():
        print("self.factor_b")
      if not self.radii.is_contiguous():
        print("self.radii")
      if not self.normals.is_contiguous():
        print("self.normals")
      if not self.xyz_gradient_accum_norm.is_contiguous():
        print("self.xyz_gradient_accum_norm")
      if not self.num_accum.is_contiguous():
        print("self.num_accum")
      if not self.sph_gauss_features.is_contiguous():
        print("self.sph_gauss_features")
      if not self.bandwidth_sharpness.is_contiguous():
        print("self.bandwidth_sharpness")
      if not self.lobe_axis.is_contiguous():
        print("self.lobe_axis")
      exit(0)

  @torch.no_grad()
  def densification_postfix(self, new_xyz, new_features_dc, new_features_rest, new_factor_a, new_factor_b,
                            new_scaling, new_normal,
                            new_sph_gauss_features, new_bandwidth_sharpness, new_lobe_axis, quiet=True,
                            grown_iteration=0):
      d = {"xyz": new_xyz,
      "rgb": new_features_dc,
      "sh": new_features_rest,
      "factor_a": new_factor_a,
      "factor_b": new_factor_b,
      "radii" : new_scaling,
      "normals" : new_normal,
      "sph_gauss_features": new_sph_gauss_features,
      "bandwidth_sharpness": new_bandwidth_sharpness,
      "lobe_axis": new_lobe_axis}

      dict_tensor=self.optim_managers._cat_tensors(d,dim=0)

      self.positions = dict_tensor["xyz"]
      self.rgb = dict_tensor["rgb"]
      self.spherical_harmonics = dict_tensor["sh"]
      self.factor_a = dict_tensor["factor_a"]
      self.factor_b = dict_tensor["factor_b"]
      self.radii = dict_tensor["radii"]
      self.normals = dict_tensor["normals"]
      self.sph_gauss_features = dict_tensor["sph_gauss_features"]
      self.bandwidth_sharpness = dict_tensor["bandwidth_sharpness"]
      self.lobe_axis = dict_tensor["lobe_axis"]

      self.xyz_gradient_accum_norm = torch.zeros((self.positions.shape[0]), device="cuda")
      self.num_accum = torch.zeros((self.positions.shape[0]), device="cuda")
      new_num_accum_gnv = torch.zeros((len(new_xyz)), device="cuda")
      self.num_accum_gnv = torch.cat((self.num_accum_gnv,new_num_accum_gnv),dim=0)
      old_grown_iterations = (
        self.grown_iterations
        if len(self.grown_iterations) == self.positions.shape[0] - len(new_xyz)
        else torch.zeros(self.positions.shape[0] - len(new_xyz), dtype=torch.long, device=device)
      )
      new_grown_iterations = torch.full((len(new_xyz),), int(grown_iteration), dtype=torch.long, device=device)
      self.grown_iterations = torch.cat((old_grown_iterations, new_grown_iterations), dim=0)
      old_radius_caps = (
        self.grown_radius_caps
        if len(self.grown_radius_caps) == self.positions.shape[0] - len(new_xyz)
        else torch.full_like(self.radii[:-len(new_xyz)], float("inf"))
      )
      self.grown_radius_caps = torch.cat(
        (old_radius_caps, torch.full_like(new_scaling, float("inf"))), dim=0
      )
      #Nombre de points ajoutés
      if not quiet:
        print("Number of points added: ",len(new_xyz))

  @torch.no_grad()
  def densify_and_split(self, grads, grad_threshold, scene_extent, N=2, quiet=True, grown_iteration=0):
      if not quiet:
        print("Densify and split")
      n_init_points = self.positions.shape[0]
      # Extract points that satisfy the gradient condition
      padded_grad = torch.zeros((n_init_points), device="cuda")
      padded_grad[:grads.shape[0]] = grads.squeeze()
      selected_pts_mask = torch.where(padded_grad >= grad_threshold, True, False)

      selected_pts_mask = torch.logical_and(selected_pts_mask,self.get_scale() > 0.01*scene_extent)
      print("Points selected for splitting:", torch.sum(selected_pts_mask).item())
      stds=self.get_scale()[selected_pts_mask].repeat(N)
      #Repeat 3 times on the second dimension
      stds=stds[:,None].repeat(1,3)
      means =torch.zeros((stds.size(0), 3),device="cuda")
      samples = torch.normal(mean=means, std=stds)
      # rots = build_rotation(self.normals[selected_pts_mask]).repeat(N,1,1)

      # new_xyz = torch.bmm(rots, samples.unsqueeze(-1)).squeeze(-1) + self.positions[selected_pts_mask].repeat(N, 1)
      new_xyz = samples + self.positions[selected_pts_mask].repeat(N, 1)
      new_normal = self.normals[selected_pts_mask].repeat(N,1)
      new_factor_a= self.factor_a[selected_pts_mask].repeat(N)
      new_factor_b= self.factor_b[selected_pts_mask].repeat(N)
      new_scaling = torch.log(self.get_scale()[selected_pts_mask].repeat(N) / (0.8*N))
      new_features_dc = self.rgb[selected_pts_mask].repeat(N,1)
      new_features_rest = self.spherical_harmonics[selected_pts_mask].repeat(N,1,1)
      new_sph_gauss_features = self.sph_gauss_features[selected_pts_mask].repeat(N,1,1)
      new_bandwidth_sharpness = self.bandwidth_sharpness[selected_pts_mask].repeat(N,1)
      new_lobe_axis = self.lobe_axis[selected_pts_mask].repeat(N,1,1)

      self.densification_postfix(new_xyz, new_features_dc, new_features_rest,
                                 new_factor_a, new_factor_b,new_scaling, new_normal,
                                  new_sph_gauss_features, new_bandwidth_sharpness, new_lobe_axis,
                                  quiet=quiet, grown_iteration=grown_iteration)

      prune_filter = torch.cat((selected_pts_mask, torch.zeros(N * selected_pts_mask.sum(), device="cuda", dtype=bool)))
      self.prune_points(prune_filter)

  @torch.no_grad()
  def densify_and_clone(self, grads, grad_threshold, scene_extent, quiet=True, grown_iteration=0):
      if not quiet:
        print("Densify and clone")
      # 3D Gaussian splatting code
      # Extract points that satisfy the gradient condition
      # selected_pts_mask = torch.where(torch.norm(grads, dim=-1) >= grad_threshold, True, False)
      selected_pts_mask = torch.where(grads >= grad_threshold, True, False)
      selected_pts_mask = torch.logical_and(selected_pts_mask,self.get_scale()<= 0.01*scene_extent)
      print("Points selected for cloning:", torch.sum(selected_pts_mask).item())

      new_xyz = self.positions[selected_pts_mask]
      new_features_dc = self.rgb[selected_pts_mask]
      new_features_rest = self.spherical_harmonics[selected_pts_mask]
      new_factor_a= self.factor_a[selected_pts_mask]
      new_factor_b= self.factor_b[selected_pts_mask]
      new_scaling = self.radii[selected_pts_mask]
      new_normal = self.normals[selected_pts_mask]

      new_sph_gauss_features = self.sph_gauss_features[selected_pts_mask]
      new_bandwidth_sharpness = self.bandwidth_sharpness[selected_pts_mask]
      new_lobe_axis = self.lobe_axis[selected_pts_mask]
      self.densification_postfix(new_xyz, new_features_dc, new_features_rest, new_factor_a, new_factor_b,new_scaling, new_normal,
                                new_sph_gauss_features, new_bandwidth_sharpness, new_lobe_axis,
                                quiet=quiet, grown_iteration=grown_iteration)

  @torch.no_grad()
  def grow_points_from_surface_hits(
      self,
      candidate_xyz,
      distance_threshold,
      iteration,
      max_distance_threshold=None,
      k_neighbors=8,
      max_new_points=256,
      max_reference_points=None,
      distance_chunk_size=256,
      exact_recheck=False,
      initialization="interpolate",
      zero_constraint_blend=1.0,
      max_radius_growth_factor=0.0,
      quiet=True):
    """
    Add new support points proposed by ray-surface growing.

    This is intentionally separate from the older gradient-based densification
    path. New attributes are initialized as inverse-distance weighted averages
    of the nearest existing supports, which keeps the new HRBF/color parameters
    coherent with the local model state.
    """
    if candidate_xyz is None or candidate_xyz.numel() == 0:
      return 0

    candidate_xyz = candidate_xyz.to(device=device, dtype=self.positions.dtype).reshape(-1, 3)
    n_existing = len(self.positions)
    if n_existing == 0:
      return 0

    k = min(int(k_neighbors), n_existing)
    max_new_points = int(max_new_points)
    max_reference_points = int(max_reference_points or 0)
    distance_chunk_size = max(1, int(distance_chunk_size))
    distance_threshold = float(distance_threshold)
    max_distance_threshold = float(max_distance_threshold) if max_distance_threshold is not None else 0.0
    initialization = str(initialization)
    if initialization not in {
      "interpolate", "zero_constraint", "conservative_split", "neutral"
    }:
      raise ValueError(f"Unknown surface growing initialization: {initialization}")
    zero_constraint_blend = float(zero_constraint_blend)
    max_radius_growth_factor = float(max_radius_growth_factor)
    if not 0.0 <= zero_constraint_blend <= 1.0:
      raise ValueError("zero_constraint_blend must be in [0, 1]")
    if max_reference_points > 0 and n_existing > max_reference_points:
      reference_idx = torch.randperm(n_existing, device=device)[:max_reference_points]
      reference_positions = self.positions[reference_idx]
    else:
      reference_idx = None
      reference_positions = self.positions

    min_dist_chunks = []
    nn_idx_chunks = []
    for chunk in candidate_xyz.split(distance_chunk_size, dim=0):
      dists = torch.cdist(chunk, reference_positions)
      min_dist, _ = dists.min(dim=1)
      _, nn_idx = torch.topk(dists, k=k, largest=False, dim=1)
      if reference_idx is not None:
        nn_idx = reference_idx[nn_idx]
      min_dist_chunks.append(min_dist)
      nn_idx_chunks.append(nn_idx)
      del dists

    min_dist = torch.cat(min_dist_chunks, dim=0)
    nn_idx = torch.cat(nn_idx_chunks, dim=0)
    keep = min_dist > distance_threshold
    if max_distance_threshold > 0.0:
      keep = keep & (min_dist < max_distance_threshold)
    if keep.sum() == 0:
      return 0

    candidate_xyz = candidate_xyz[keep]
    nn_idx = nn_idx[keep]
    min_dist = min_dist[keep]

    if candidate_xyz.shape[0] > max_new_points:
      order = torch.argsort(min_dist, descending=True)[:max_new_points]
      candidate_xyz = candidate_xyz[order]
      nn_idx = nn_idx[order]

    # A random reference subset is useful as a cheap proposal stage, but can
    # mistake an already-covered point for a hole. Optionally verify the small
    # finalist set against every current primitive before inserting anything.
    if exact_recheck and reference_idx is not None and len(candidate_xyz):
      exact_min_chunks = []
      exact_nn_chunks = []
      for chunk in candidate_xyz.split(distance_chunk_size, dim=0):
        dists = torch.cdist(chunk, self.positions)
        exact_min, _ = dists.min(dim=1)
        _, exact_nn = torch.topk(dists, k=k, largest=False, dim=1)
        exact_min_chunks.append(exact_min)
        exact_nn_chunks.append(exact_nn)
        del dists
      exact_min = torch.cat(exact_min_chunks)
      exact_nn = torch.cat(exact_nn_chunks)
      exact_keep = exact_min > distance_threshold
      if max_distance_threshold > 0.0:
        exact_keep &= exact_min < max_distance_threshold
      candidate_xyz = candidate_xyz[exact_keep]
      nn_idx = exact_nn[exact_keep]
      if not len(candidate_xyz):
        return 0

    neighbor_pos = self.positions[nn_idx]
    weights = 1.0 / (torch.norm(candidate_xyz[:, None, :] - neighbor_pos, dim=2) + 1e-6)
    weights = weights / weights.sum(dim=1, keepdim=True)

    def avg(values):
      return (values[nn_idx] * weights.reshape(weights.shape[0], weights.shape[1], *([1] * (values.ndim - 1)))).sum(dim=1)

    new_xyz = candidate_xyz.contiguous()
    new_features_dc = avg(self.rgb).contiguous()
    new_features_rest = avg(self.spherical_harmonics).contiguous()
    new_factor_a = avg(self.factor_a).contiguous()
    new_factor_b = avg(self.factor_b).contiguous()
    new_scaling = avg(self.radii).contiguous()
    new_normal = avg(self.normals).contiguous()
    new_normal = new_normal / torch.clamp(torch.norm(new_normal, dim=1, keepdim=True), min=1e-8)
    new_sph_gauss_features = avg(self.sph_gauss_features).contiguous()
    new_bandwidth_sharpness = avg(self.bandwidth_sharpness).contiguous()
    new_lobe_axis = avg(self.lobe_axis).contiguous()
    split_optimizer_state = None
    if initialization == "neutral":
      # A zero-coefficient HRBF support is exactly neutral at insertion.  Its
      # coefficients can subsequently grow only when rendering gradients from
      # the training views justify a surface contribution.
      new_factor_a = torch.zeros_like(new_factor_a)
      new_factor_b = torch.zeros_like(new_factor_b)
    if initialization == "conservative_split":
      # Interpolated insertion duplicates a local HRBF contribution.  Share
      # the nearest parent's coefficients between that parent and all of its
      # children instead.  The field is then exactly preserved for co-located
      # supports and approximately preserved for the small accepted offsets.
      parent_idx = nn_idx[:, 0]
      unique_parent, parent_inverse, child_count = torch.unique(
        parent_idx, return_inverse=True, return_counts=True
      )
      divisor = (child_count + 1).to(self.factor_a.dtype)
      child_divisor = divisor[parent_inverse]
      parent_factor_a = self.factor_a[unique_parent].clone()
      parent_factor_b = self.factor_b[unique_parent].clone()
      new_factor_a = (parent_factor_a[parent_inverse] / child_divisor).contiguous()
      new_factor_b = (parent_factor_b[parent_inverse] / child_divisor).contiguous()
      new_scaling = self.radii[parent_idx].clone().contiguous()
      new_normal = self.normals[parent_idx].clone().contiguous()

      split_optimizer_state = {}
      for name in ("factor_a", "factor_b"):
        manager = self.optim_managers.optimizer_manager_dict[name]
        parameter = manager.optimizer.param_groups[0]["params"][0]
        state = manager.optimizer.state.get(parameter)
        if state is not None and state.get("exp_avg") is not None:
          first = state["exp_avg"][unique_parent].clone() / divisor
          second = state["exp_avg_sq"][unique_parent].clone() / (divisor * divisor)
          split_optimizer_state[name] = (
            first[parent_inverse].contiguous(), second[parent_inverse].contiguous()
          )
          state["exp_avg"][unique_parent] = first
          state["exp_avg_sq"][unique_parent] = second
      self.factor_a[unique_parent] = parent_factor_a / divisor
      self.factor_b[unique_parent] = parent_factor_b / divisor
    if initialization == "zero_constraint":
      # Enforce the actual HRBF surface condition at every accepted anchor.
      # At the centre of a newly inserted Gaussian its beta term is zero and
      # its scalar contribution is a/(2*pi), hence a_new=-2*pi*f_current.
      # The current value is evaluated from the same local primitives already
      # selected for attribute interpolation and with the renderer's 3r cut.
      local_positions = self.positions[nn_idx]
      local_radii = self.get_scale()[nn_idx]
      delta = candidate_xyz[:, None, :] - local_positions
      dist2 = torch.sum(delta * delta, dim=2)
      r2 = local_radii * local_radii
      active = dist2 <= 9.0 * r2
      weight = torch.exp(-dist2 / (2.0 * r2)) / (2.0 * torch.pi)
      beta = self.factor_b[nn_idx, None] * self.normals[nn_idx]
      h = self.factor_a[nn_idx] + torch.sum(delta * beta, dim=2) / local_radii
      current_f = 0.5 + torch.where(active, weight * h, torch.zeros_like(weight)).sum(dim=1)
      constrained_factor_a = -2.0 * torch.pi * current_f
      new_factor_a = torch.lerp(
        new_factor_a, constrained_factor_a, zero_constraint_blend
      ).contiguous()
      if not quiet:
        print(
          "Zero-constraint growing current field:",
          f"mean_abs={current_f.abs().mean().item():.6g}",
          f"p90_abs={torch.quantile(current_f.abs(), 0.9).item():.6g}",
        )
    self.densification_postfix(
      new_xyz,
      new_features_dc,
      new_features_rest,
      new_factor_a,
      new_factor_b,
      new_scaling,
      new_normal,
      new_sph_gauss_features,
      new_bandwidth_sharpness,
      new_lobe_axis,
      quiet=quiet,
      grown_iteration=iteration,
    )

    if max_radius_growth_factor > 0.0:
      self.grown_radius_caps[-len(new_xyz):] = (
        new_scaling + math.log(max_radius_growth_factor)
      )

    if split_optimizer_state is not None:
      for name, (new_first, new_second) in split_optimizer_state.items():
        manager = self.optim_managers.optimizer_manager_dict[name]
        parameter = manager.optimizer.param_groups[0]["params"][0]
        state = manager.optimizer.state.get(parameter)
        if state is not None:
          state["exp_avg"][-len(new_xyz):] = new_first
          state["exp_avg_sq"][-len(new_xyz):] = new_second

    if not quiet:
      print(f"Surface growing added {len(new_xyz)} points at iteration {iteration}")
    return int(len(new_xyz))


  @torch.no_grad()
  def densify_and_prune(self, max_grad, extent, cameras, quiet=True, iteration=0):
    print("Points before densification and pruning:", len(self.positions))
    grads = self.xyz_gradient_accum_norm / self.num_accum
    grads[grads.isnan()] = 0.0
    if not quiet:
      print("mean grads : ", torch.mean(grads))

    NB_MAX_PRIMITIVES = 6000000
    if len(self.positions) <= NB_MAX_PRIMITIVES:
      self.densify_and_clone(grads, max_grad, extent, quiet=quiet, grown_iteration=iteration)
      self.densify_and_split(grads, max_grad, extent, quiet=quiet, grown_iteration=iteration)


    print("Points after densification and pruning:", len(self.positions))
    torch.cuda.empty_cache()

  @torch.no_grad()
  def reorder_zordercurve(self):
    print("Reordering the point cloud using the z-order curve")
    #Quantify pos min and max
    pos_quant,_,_=quantify_pos_min_max(self.positions,nbits=10)
    #Compute the z-order curve
    code=morton_code(pos_quant)
    #Sort indexes
    reordering_index=torch.argsort(code)
    dict_reordered_tensors=self.optim_managers._reorder_tensors(reordering_index)

    self.positions=dict_reordered_tensors["xyz"]
    self.rgb=dict_reordered_tensors["rgb"]
    self.spherical_harmonics=dict_reordered_tensors["sh"]
    self.factor_a=dict_reordered_tensors["factor_a"]
    self.factor_b=dict_reordered_tensors["factor_b"]
    self.radii=dict_reordered_tensors["radii"]
    self.normals=dict_reordered_tensors["normals"]
    self.sph_gauss_features=dict_reordered_tensors["sph_gauss_features"]
    self.bandwidth_sharpness=dict_reordered_tensors["bandwidth_sharpness"]
    self.lobe_axis=dict_reordered_tensors["lobe_axis"]

    self.xyz_gradient_accum_norm=self.xyz_gradient_accum_norm[reordering_index]
    self.num_accum=self.num_accum[reordering_index]
    self.num_accum_gnv=self.num_accum_gnv[reordering_index]
    self.grown_iterations=(
      self.grown_iterations[reordering_index]
      if len(self.grown_iterations) == len(reordering_index)
      else torch.zeros(len(self.positions), dtype=torch.long, device=device)
    )
    self.grown_radius_caps=(
      self.grown_radius_caps[reordering_index]
      if len(self.grown_radius_caps) == len(reordering_index)
      else torch.full_like(self.radii, float("inf"))
    )
    #Check it is contiguous
    self.check_contiguous()
    return reordering_index
