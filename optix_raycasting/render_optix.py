from utils import general_utils as utilities
from optix_raycasting import optix_utils as u_ox
import torch
import cupy as cp
import numpy as np

from torch.utils.dlpack import to_dlpack

with open('optix_raycasting/cuda_train/forward/vec_math.h') as f:
    code = f.read()
with open('utils/sh_utils.cu') as f:
    code += f.read()
cupy_module = cp.RawModule(code=code)
cuda_backward_sh = cupy_module.get_function('backward_sh')
cuda_forward_sh = cupy_module.get_function('forward_sh')

def compute_cupy_rgb(camera_center,cupy_positions,cupy_color_features,
                          cp_sph_gauss_features,cp_bandwidth_sharpness,cp_lobe_axis,num_sph_gauss,
                          degree_sh):
  with torch.no_grad():
    num_points=len(cupy_positions)
    block_size=128
    num_blocks=(num_points+block_size-1)//block_size
    cupy_camera_center=cp.from_dlpack(to_dlpack(camera_center.contiguous()))
    cp_colors_rgb=cp.zeros((num_points*3),dtype=cp.float32)
    cuda_forward_sh((num_blocks,),(block_size,),
                      (cupy_camera_center,cupy_positions,cupy_color_features, cp_sph_gauss_features,cp_bandwidth_sharpness,cp_lobe_axis,
                      num_sph_gauss,
                      degree_sh,num_points,cp_colors_rgb))
    return cp_colors_rgb
  
def compute_cupy_sh_grad(camera_center,cupy_positions,cupy_color_features,
                          cp_sph_gauss_features,cp_bandwidth_sharpness,cp_lobe_axis,num_sph_gauss,
                          degree_sh,cp_color_features_grad):
  with torch.no_grad():
    num_points=len(cupy_positions)
    dL_dsh=cp.zeros((num_points*3*(degree_sh+1)**2),dtype=cp.float32)
    dL_dpos=cp.zeros((num_points,3),dtype=cp.float32)
    dL_dsph_gauss=cp.zeros((num_points*num_sph_gauss*3),dtype=cp.float32)
    dL_dbandwidth_sharpness=cp.zeros((num_points*num_sph_gauss),dtype=cp.float32)
    dL_dlobe_axis=cp.zeros((num_points*num_sph_gauss*3),dtype=cp.float32)
    block_size=128
    num_blocks=(num_points+block_size-1)//block_size
    cupy_camera_center=cp.from_dlpack(to_dlpack(camera_center.contiguous()))
    cuda_backward_sh((num_blocks,),(block_size,),
                      (cupy_camera_center,cupy_positions,cupy_color_features, cp_sph_gauss_features,cp_bandwidth_sharpness,cp_lobe_axis,
                      num_sph_gauss,
                      degree_sh,num_points,cp_color_features_grad,dL_dsh,dL_dpos,
                      dL_dsph_gauss,dL_dbandwidth_sharpness,dL_dlobe_axis))
    return dL_dsh, dL_dpos,dL_dsph_gauss,dL_dbandwidth_sharpness,dL_dlobe_axis
  
class RenderOptixSettings:
    def __init__(self, context,update, gas, program_grps_fwd, pipeline_fwd,
                 program_grps_bwd, pipeline_bwd, viewpoint_cam,
                 max_prim_slice,num_sph_gauss,iteration,jitter,rnd_sample,supersampling,white_background,
                 hit_prim_idx, profile_timing=False, check_grad_anomaly=False, sync_launches=True,
                 use_transmittance_grad=True, use_entropy_grad=True, atomic_grad_mask=0x7f):
        self.context= context
        self.update = update
        self.gas = gas
        self.program_grps_fwd = program_grps_fwd
        self.pipeline_fwd = pipeline_fwd
        self.program_grps_bwd = program_grps_bwd
        self.pipeline_bwd = pipeline_bwd
        self.viewpoint_cam = viewpoint_cam
        self.max_prim_slice = max_prim_slice
        self.num_sph_gauss=num_sph_gauss
        self.iteration=iteration
        self.jitter=jitter
        self.rnd_sample=rnd_sample
        self.supersampling=supersampling
        self.white_background = white_background
        self.hit_prim_idx=hit_prim_idx
        self.profile_timing = profile_timing
        self.check_grad_anomaly = check_grad_anomaly
        self.sync_launches = sync_launches
        self.use_transmittance_grad = use_transmittance_grad
        self.use_entropy_grad = use_entropy_grad
        self.atomic_grad_mask = atomic_grad_mask
        self.dict_time={}


class RenderOptixFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,positions,radii,factor_b,normals,factor_a,color_features,
                sph_gauss_features,bandwidth_sharpness,lobe_axis,global_scale,settings):
      debug_forward = bool(getattr(settings, "debug_forward", False))
      if debug_forward:
        print("render_forward:torch2cupy:start", flush=True)
      dict_time={}
      profile_timing = bool(getattr(settings, "profile_timing", False))
      if profile_timing:
        s0=torch.cuda.Event(enable_timing=True)
        e0=torch.cuda.Event(enable_timing=True)
        s0.record()
      # Flatten appearance tensors for the CUDA kernels.
      (
          cp_positions, cp_radii, cp_factor_b, cp_normals, cp_factor_a,
          cp_color_features, cp_sph_gauss_features, cp_bandwidth_sharpness, cp_lobe_axis,
      ) = utilities.torch2cupy(
          positions, radii, factor_b, normals, factor_a,
          color_features.reshape(-1), sph_gauss_features.reshape(-1),
          bandwidth_sharpness.reshape(-1), lobe_axis.reshape(-1),
      )
      if debug_forward:
        print("render_forward:bboxes:start", flush=True)
      if getattr(settings, "freeze_trace_geometry", False):
        bb_min=settings.frozen_bbox_min
        bb_max=settings.frozen_bbox_max
      else:
        bboxes = u_ox.compute_spheres_bbox(cp_positions,cp_radii)
        bb_min=bboxes[:,:3].min(axis=0)
        bb_max=bboxes[:,3:].max(axis=0)
        if settings.update:
          if debug_forward:
            print("render_forward:gas:update", flush=True)
          u_ox.update_acceleration_structure(settings.gas, bboxes)
        else:
          if debug_forward:
            print("render_forward:gas:create", flush=True)
          settings.gas= u_ox.create_acceleration_structure(settings.context, bboxes)
      if debug_forward:
        print("render_forward:sbt:start", flush=True)
      if getattr(settings, "freeze_trace_geometry", False):
        sbt_fwd = settings.frozen_sbt_fwd
      else:
        sbt_fwd = u_ox.create_sbt(settings.program_grps_fwd, cp_positions,cp_radii,cp_normals)
      if debug_forward:
        print("render_forward:sbt:done", flush=True)
      order_sh=int(np.sqrt(color_features.shape[2]).item()-1)
      if debug_forward:
        print("render_forward:order_sh:done", flush=True)
      
      if profile_timing:
        e0.record()
        torch.cuda.synchronize()
        dict_time["time_to_prepare"]=s0.elapsed_time(e0)
        s1=torch.cuda.Event(enable_timing=True)
        e1=torch.cuda.Event(enable_timing=True)
        s1.record()
      else:
        dict_time["time_to_prepare"]=0.0
      if debug_forward:
        print("render_forward:rgb:start", flush=True)

      cp_rgb=compute_cupy_rgb(settings.viewpoint_cam.camera_center,cp_positions,cp_color_features,
                cp_sph_gauss_features,cp_bandwidth_sharpness,cp_lobe_axis,settings.num_sph_gauss,
                order_sh)
      if profile_timing:
        e1.record()
        torch.cuda.synchronize()
        dict_time["time_to_compute_rgb"]=s1.elapsed_time(e1)
        s2=torch.cuda.Event(enable_timing=True)
        e2=torch.cuda.Event(enable_timing=True)
        s2.record()
      else:
        dict_time["time_to_compute_rgb"]=0.0
      if debug_forward:
        print("render_forward:pipeline:start", flush=True)
      cp_ray_colors, cp_ray_transmittance, cp_ray_entropy, cp_ray_entropy_pg1 = u_ox.launch_pipeline_forward(settings.pipeline_fwd,sbt_fwd, settings.gas,bb_min,bb_max,settings.viewpoint_cam,
                                                  global_scale,
                                                  cp_factor_a,cp_factor_b,
                                                  cp_rgb,
                                                  cp_positions,cp_radii,cp_normals,
                                                  max_prim_slice=settings.max_prim_slice,iteration=settings.iteration,
                                                  jitter=settings.jitter, rnd_sample=settings.rnd_sample, supersampling=settings.supersampling,
                                                  white_background=settings.white_background, hit_prim_idx=settings.hit_prim_idx,
                                                  sync_launches=settings.sync_launches)
      if profile_timing:
        e2.record()
        torch.cuda.synchronize()
        dict_time["time_to_render"]=s2.elapsed_time(e2)
      else:
        dict_time["time_to_render"]=0.0
      if debug_forward:
        print("render_forward:cupy2torch:start", flush=True)
      [ray_colors, rgb, ray_transmittance, ray_entropy, ray_entropy_pg1] = utilities.cupy2torch(
          cp_ray_colors, cp_rgb, cp_ray_transmittance, cp_ray_entropy, cp_ray_entropy_pg1,
      )
      settings.ray_transmittance = ray_transmittance.detach()
      settings.ray_entropy = ray_entropy.detach()

      ctx.settings = settings
      ctx.save_for_backward(
          positions, radii, factor_b, normals, factor_a, color_features,
          sph_gauss_features, bandwidth_sharpness, lobe_axis,
          rgb, ray_colors.clone(), ray_transmittance, ray_entropy_pg1, global_scale,
      )
      ctx.bb_min=bb_min
      ctx.bb_max=bb_max
      ctx.order_sh=order_sh
      
      settings.dict_time=dict_time
      
      return ray_colors, ray_transmittance, ray_entropy


    @staticmethod
    def backward(ctx, dloss_dray_colors, dloss_dray_transmittance, dloss_dray_entropy):
      settings=ctx.settings
      bb_min=ctx.bb_min
      bb_max=ctx.bb_max
      order_sh=ctx.order_sh
      (
          positions, radii, factor_b, normals, factor_a, color_features,
          sph_gauss_features, bandwidth_sharpness, lobe_axis,
          rgb, ray_colors, ray_transmittance, ray_entropy_pg1, global_scale,
      ) = ctx.saved_tensors
      if not dloss_dray_colors.is_contiguous():
        dloss_dray_colors=dloss_dray_colors.contiguous()
      if dloss_dray_transmittance is None:
        if getattr(settings, "use_transmittance_grad", True):
          dloss_dray_transmittance=torch.zeros_like(ray_transmittance)
        else:
          dloss_dray_transmittance=ray_transmittance
      if not dloss_dray_transmittance.is_contiguous():
        dloss_dray_transmittance=dloss_dray_transmittance.contiguous()
      if dloss_dray_entropy is None:
        if getattr(settings, "use_entropy_grad", True):
          dloss_dray_entropy=torch.zeros_like(ray_entropy_pg1)
        else:
          dloss_dray_entropy=ray_entropy_pg1
      if not dloss_dray_entropy.is_contiguous():
        dloss_dray_entropy=dloss_dray_entropy.contiguous()

      (
          cp_positions, cp_radii, cp_factor_b, cp_normals, cp_factor_a,
          cp_color_features, cp_sph_gauss_features, cp_bandwidth_sharpness, cp_lobe_axis,
          cp_rgb, cp_ray_colors, cp_ray_transmittance, cp_ray_entropy_pg1,
          cp_dloss_dray_colors, cp_dloss_dray_transmittance, cp_dloss_dray_entropy,
      ) = utilities.torch2cupy(
          positions, radii, factor_b, normals, factor_a,
          color_features.reshape(-1), sph_gauss_features.reshape(-1),
          bandwidth_sharpness.reshape(-1), lobe_axis.reshape(-1),
          rgb, ray_colors, ray_transmittance, ray_entropy_pg1,
          dloss_dray_colors, dloss_dray_transmittance, dloss_dray_entropy,
      )
      if getattr(settings, "freeze_trace_geometry", False):
        sbt_bwd = settings.frozen_sbt_bwd
      else:
        sbt_bwd = u_ox.create_sbt(settings.program_grps_bwd, cp_positions,cp_radii,cp_normals)
      
      profile_timing = bool(getattr(settings, "profile_timing", False))
      if profile_timing:
        sbackward=torch.cuda.Event(enable_timing=True)
        ebackward=torch.cuda.Event(enable_timing=True)
        sbackward.record()

      cp_factor_a_grad,cp_factor_b_grad,cp_color_features_grad,cp_positions_grad,cp_radii_grad,cp_normals_grad,cp_global_scale_grad= u_ox.launch_pipeline_backward(
                                                                            settings.pipeline_bwd, sbt_bwd, settings.gas,bb_min,bb_max,
                                                                            settings.viewpoint_cam,
                                                                            global_scale,
                                                                            cp_factor_a,cp_rgb,
                                                                            cp_positions,cp_radii,cp_factor_b,cp_normals,
                                                                            cp_ray_colors,cp_ray_transmittance,cp_dloss_dray_colors,cp_dloss_dray_transmittance,cp_ray_entropy_pg1,cp_dloss_dray_entropy,
                                                                            max_prim_slice=settings.max_prim_slice,iteration=settings.iteration,
                                                                            jitter=settings.jitter, rnd_sample=settings.rnd_sample,
                                                                            supersampling=settings.supersampling, 
                                                                            hit_prim_idx=settings.hit_prim_idx,
                                                                            sync_launches=settings.sync_launches,
                                                                            use_transmittance_grad=settings.use_transmittance_grad,
                                                                            use_entropy_grad=settings.use_entropy_grad,
                                                                            atomic_grad_mask=getattr(settings, "atomic_grad_mask", 0x7f)
                                                                          )
      if getattr(settings, "check_grad_anomaly", False):
        # These reductions scan large GPU buffers and synchronize with Python, so keep
        # them for debugging only.
        if cp.isnan(cp_factor_a_grad).any():
          print("cp_factor_a_grad has nan values")
          exit(0)
        if cp.isnan(cp_positions_grad).any():
          print("cp_positions_grad has nan values")
          exit(0)
        if cp.isnan(cp_radii_grad).any():
          print("cp_radii_grad has nan values")
          exit(0)
        if cp.isnan(cp_factor_b_grad).any():
          print("cp_factor_b_grad has nan values")
          exit(0)
        if cp.isnan(cp_normals_grad).any():
          print("cp_normals_grad has nan values")
          exit(0)
        if cp.isnan(cp_color_features_grad).any():
          print("cp_color_features_grad has nan values")
          exit(0)
        if cp.isnan(cp_global_scale_grad).any():
          print("cp_global_scale_grad has nan values")
          exit(0)
        if cp.isinf(cp_factor_a_grad).any():
          print("cp_factor_a_grad has inf values")
          exit(0)
        if cp.isinf(cp_positions_grad).any():
          print("cp_positions_grad has inf values")
          exit(0)
        if cp.isinf(cp_radii_grad).any():
          print("cp_radii_grad has inf values")
          exit(0)
        if cp.isinf(cp_factor_b_grad).any():
          print("cp_factor_b_grad has inf values")
          exit(0)
        if cp.isinf(cp_normals_grad).any():
          print("cp_normals_grad has inf values")
          exit(0)
        if cp.isinf(cp_color_features_grad).any():
          print("cp_color_features_grad has inf values")
          exit(0)
        if cp.isinf(cp_global_scale_grad).any():
          print("cp_global_scale_grad has inf values")
          exit(0)
        
      if profile_timing:
        ebackward.record()
        torch.cuda.synchronize()
        settings.dict_time["time_to_backward"]=sbackward.elapsed_time(ebackward)
      else:
        settings.dict_time["time_to_backward"]=0.0
      
      if order_sh == 0 and settings.num_sph_gauss == 0:
        cp_sh_grad = cp_color_features_grad * np.float32(0.28209479177387814)
        dL_dsph_gauss = cp.empty((0,), dtype=cp.float32)
        dL_dbandwidth_sharpness = cp.empty((0,), dtype=cp.float32)
        dL_dlobe_axis = cp.empty((0,), dtype=cp.float32)
      else:
        cp_sh_grad, dL_dpos_dir,dL_dsph_gauss,dL_dbandwidth_sharpness,dL_dlobe_axis=compute_cupy_sh_grad(settings.viewpoint_cam.camera_center,
                                                             cp_positions,cp_color_features,
                                                             cp_sph_gauss_features,cp_bandwidth_sharpness,cp_lobe_axis,settings.num_sph_gauss,
                                                             order_sh,cp_color_features_grad)
        cp_positions_grad+=dL_dpos_dir
      cp_sh_grad=cp_sh_grad.reshape(cp_positions.shape[0],3,(order_sh+1)**2)
      (
          global_scale_grad, factor_a_grad, color_features_grad,
          positions_grad, radii_grad, factor_b_grad, normals_grad,
          sph_gauss_feat_grad, bandwidth_sharpness_grad, lobe_axis_grad,
      ) = utilities.cupy2torch(
          cp_global_scale_grad, cp_factor_a_grad, cp_sh_grad,
          cp_positions_grad, cp_radii_grad, cp_factor_b_grad, cp_normals_grad,
          dL_dsph_gauss, dL_dbandwidth_sharpness, dL_dlobe_axis,
      )
      if settings.num_sph_gauss!=0:
        bandwidth_sharpness_grad=bandwidth_sharpness_grad.reshape(-1,settings.num_sph_gauss)
        lobe_axis_grad=lobe_axis_grad.reshape(-1,settings.num_sph_gauss,3)
        sph_gauss_feat_grad=sph_gauss_feat_grad.reshape(-1,3,settings.num_sph_gauss)
      else:
        bandwidth_sharpness_grad=None
        lobe_axis_grad=None
        sph_gauss_feat_grad=None

      # Match the forward input order. The settings object has no gradient.
      grads = (
          positions_grad, radii_grad, factor_b_grad, normals_grad, factor_a_grad,
          color_features_grad, sph_gauss_feat_grad, bandwidth_sharpness_grad,
          lobe_axis_grad, global_scale_grad, None,
      )
      return grads

      
