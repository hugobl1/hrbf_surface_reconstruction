import optix as ox
import cupy as cp
import os
import math
import torch
from torch.utils.dlpack import to_dlpack
from utils.cuda_utils import optix_nvrtc_compile_flags

#Read the SIGMA_THRESHOLD in respective cuda_train/forward/gaussians_aabb.h
header_train_forward= os.path.join(os.path.dirname(__file__), "cuda_train/forward", "gaussians_aabb.h")
header_train_backward= os.path.join(os.path.dirname(__file__), "cuda_train/backward", "gaussians_aabb.h")
header_test= os.path.join(os.path.dirname(__file__), "cuda_test", "gaussians_aabb.h")
header_gui= os.path.join(os.path.dirname(__file__), "cuda_gui", "gaussians_aabb.h")

def get_SIGMA_THRESHOLD(file_name):
    file=open(file_name, "r")
    lines=file.readlines()
    file.close()
    for line in lines:
        if "SIGMA_THRESHOLD" in line:
            SIGMA_THRESHOLD=line.split()[2]
            #Remove f at the end of the number
            SIGMA_THRESHOLD=float(SIGMA_THRESHOLD[:-1])
            break
    return SIGMA_THRESHOLD

sigma_threshold_train_forward=get_SIGMA_THRESHOLD(header_train_forward)
sigma_threshold_train_backward=get_SIGMA_THRESHOLD(header_train_backward)
sigma_threshold_test=get_SIGMA_THRESHOLD(header_test)
sigma_threshold_gui=get_SIGMA_THRESHOLD(header_gui)
if sigma_threshold_train_forward!=sigma_threshold_train_backward or sigma_threshold_train_forward!=sigma_threshold_test or sigma_threshold_train_forward!=sigma_threshold_gui:
    raise ValueError("SIGMA_THRESHOLD is not the same in all headers")
else:
    SIGMA_THRESHOLD=sigma_threshold_train_forward


SPHERE_SUPPORT_FACTOR = 3.0


def compute_spheres_bbox(centers, radii, support_factor=SPHERE_SUPPORT_FACTOR):
    """Build conservative AABBs for spheres of radius support_factor * radii."""
    if support_factor <= 0:
        raise ValueError("support_factor must be positive")
    extents = support_factor * radii[:, None]
    out = cp.empty((centers.shape[0], 6), dtype='f4')
    out[:, :3] = centers - extents
    out[:, 3:] = centers + extents
    return out

def create_acceleration_structure(ctx, bboxes):
    build_input = ox.BuildInputCustomPrimitiveArray([bboxes], num_sbt_records=1, flags=[ox.GeometryFlags.REQUIRE_SINGLE_ANYHIT_CALL])
    gas = ox.AccelerationStructure(ctx, [build_input], compact=False,allow_update=True,prefer_fast_build=False)
    return gas

def update_acceleration_structure(gas, bboxes):
    build_input = ox.BuildInputCustomPrimitiveArray([bboxes], num_sbt_records=1, flags=[ox.GeometryFlags.REQUIRE_SINGLE_ANYHIT_CALL])
    gas.update(build_input)

def create_context(log):
    logger = ox.Logger(log)
    ctx = ox.DeviceContext(validation_mode=False, log_callback_function=logger, log_callback_level=4)
    ctx.cache_enabled = False
    return ctx

def create_module(ctx, pipeline_opts, stage, hard_support_3r=True, *, radiance_mode="coupled"):
    script_dir = os.path.dirname(__file__)

    if stage == "forward":
        cuda_src = os.path.join(script_dir, "cuda_train/forward", "gaussians_aabb.cu")

    elif stage == "backward":
        cuda_src = os.path.join(script_dir, "cuda_train/backward", "gaussians_aabb.cu")

    elif stage == "test":
        cuda_src = os.path.join(script_dir, "cuda_test", "gaussians_aabb.cu")

    elif stage == "gui":
        cuda_src = os.path.join(script_dir, "cuda_gui", "gaussians_aabb.cu")

    elif stage == "gui_first_hit":
        cuda_src = os.path.join(
            script_dir,
            "cuda_gui_first_hit",
            "gaussians_aabb.cu"
        )

    elif stage == "gui_points":
        cuda_src = os.path.join(script_dir, "cuda_gui_points", "gaussians_aabb.cu")

    elif stage == "root_first_hit":
        cuda_src = os.path.join(script_dir, "cuda_root_first_hit", "gaussians_aabb.cu")

    else:
        raise ValueError(
            "stage must be 'forward', 'backward', 'test', 'gui', 'gui_first_hit', "
            "'gui_points' or 'root_first_hit'"
        )

    compile_opts = ox.ModuleCompileOptions(
        debug_level=ox.CompileDebugLevel.DEFAULT,
        opt_level=ox.CompileOptimizationLevel.DEFAULT
    )

    compile_flags = list(optix_nvrtc_compile_flags(ox))
    compile_flags.append(f"-I{script_dir}")
    if radiance_mode == "decoupled":
        compile_flags.append("-DHERMITE_DECOUPLED_RADIANCE=1")
    elif radiance_mode != "coupled":
        raise ValueError(f"Unknown radiance mode: {radiance_mode}")
    if hard_support_3r:
        compile_flags.append("-DHARD_SUPPORT_3R=1")
    # Diagnostic-only mode used by finite-difference checks. The production
    # marcher adapts its step to transmittance, while the handwritten backward
    # intentionally does not differentiate the resulting sample locations.
    # Freezing the step separates that estimator approximation from errors in
    # the analytic derivatives evaluated at fixed samples.
    if os.environ.get("HERMITE_FIXED_STEP_GRAD_CHECK") == "1":
        compile_flags.append("-DHERMITE_FIXED_STEP_GRAD_CHECK=1")
    if os.environ.get("HERMITE_NO_EARLY_TERMINATION_GRAD_CHECK") == "1":
        compile_flags.append("-DHERMITE_NO_EARLY_TERMINATION_GRAD_CHECK=1")
    if os.environ.get("HERMITE_ZERO_ALPHA_EPS_GRAD_CHECK") == "1":
        compile_flags.append("-DHERMITE_ZERO_ALPHA_EPS_GRAD_CHECK=1")

    module = ox.Module(
        ctx,
        cuda_src,
        compile_opts,
        pipeline_opts,
        compile_flags=compile_flags,
    )
    return module

def create_program_groups(ctx, module):
    raygen_grp = ox.ProgramGroup.create_raygen(ctx, module, "__raygen__rg")
    miss_grps = []
    miss_grp_ch=ox.ProgramGroup.create_miss(ctx, module, "__miss__ms_ch")
    miss_grp_ah=ox.ProgramGroup.create_miss(ctx, module, "__miss__ms_ah")
    miss_grps.append(miss_grp_ch)
    miss_grps.append(miss_grp_ah)
    hit_grps = []
    hit_grp_ch = ox.ProgramGroup.create_hitgroup(ctx, module,
                                                entry_function_IS="__intersection__gaussian",
                                                entry_function_CH="__closesthit__ch")
    hit_grp_ah = ox.ProgramGroup.create_hitgroup(ctx, module,
                                              entry_function_IS="__intersection__gaussian",
                                              entry_function_AH="__anyhit__ah")
    hit_grps.append(hit_grp_ch)
    hit_grps.append(hit_grp_ah)
    return [raygen_grp]+miss_grps+hit_grps


def create_pipeline(ctx, program_grps, pipeline_options,debug_level=ox.CompileDebugLevel.DEFAULT):
    link_opts = ox.PipelineLinkOptions(max_trace_depth=1, debug_level=debug_level)

    pipeline = ox.Pipeline(ctx, compile_options=pipeline_options, link_options=link_opts, program_groups=program_grps)
    pipeline.compute_stack_sizes(1,  # max_trace_depth
                                 0,  # max_cc_depth
                                 0)  # max_dc_depth
    return pipeline

def create_sbt(program_grps, positions,radii,beta_vec):
    raygen_grp, miss_grp, hit_grp = program_grps[0], program_grps[1:3], program_grps[3:]

    raygen_sbt = ox.SbtRecord(raygen_grp)
    miss_sbt = ox.SbtRecord(miss_grp)
    hit_sbt = ox.SbtRecord(hit_grp, names=('positions','radii','beta_vec'), formats=('u8','u8','u8'))
    hit_sbt['positions'] = positions.data.ptr
    hit_sbt['radii'] = radii.data.ptr
    hit_sbt['beta_vec'] = beta_vec.data.ptr
    sbt = ox.ShaderBindingTable(raygen_record=raygen_sbt, miss_records=miss_sbt, hitgroup_records=hit_sbt)
    return sbt


def launch_root_first_hit(pipeline, sbt, gas, bbox_min, bbox_max, origins, directions,
                          factor_a, factor_b, positions, radii, normals,
                          max_prim_slice, residual_tolerance=1e-3, global_scale=1.0):
    """Launch the experimental forward-slab first-zero pipeline."""
    ray_count = int(origins.shape[0])
    hit_indices = cp.empty((ray_count * max_prim_slice,), dtype=cp.int32)
    roots = cp.empty((ray_count, 3), dtype=cp.float32)
    root_t = cp.empty((ray_count,), dtype=cp.float32)
    residuals = cp.empty((ray_count,), dtype=cp.float32)
    valid = cp.zeros((ray_count,), dtype=cp.uint32)
    overflow = cp.zeros((ray_count,), dtype=cp.uint32)
    fields = [
        ('u4','ray_count'), ('u4','max_prim_slice'), ('3f4','bbox_min'),
        ('3f4','bbox_max'), ('f4','residual_tolerance'), ('f4','global_scale'), ('u8','factor_a'),
        ('u8','factor_b'), ('u8','positions'), ('u8','radii'), ('u8','normals'),
        ('u8','ray_origins'), ('u8','ray_directions'), ('u8','hit_prim_idx'),
        ('u8','roots'), ('u8','root_t'), ('u8','residuals'), ('u8','valid'),
        ('u8','overflow'), ('u8','handle'),
    ]
    params = ox.LaunchParamsRecord(
        names=[name for _, name in fields], formats=[fmt for fmt, _ in fields]
    )
    params['ray_count']=ray_count; params['max_prim_slice']=max_prim_slice
    params['bbox_min']=bbox_min.get(); params['bbox_max']=bbox_max.get()
    params['residual_tolerance']=residual_tolerance
    params['global_scale']=global_scale
    for name, array in (
        ('factor_a',factor_a), ('factor_b',factor_b), ('positions',positions),
        ('radii',radii), ('normals',normals), ('ray_origins',origins),
        ('ray_directions',directions), ('hit_prim_idx',hit_indices),
        ('roots',roots), ('root_t',root_t), ('residuals',residuals),
        ('valid',valid), ('overflow',overflow),
    ):
        params[name]=array.data.ptr
    params['handle']=gas.handle
    stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    pipeline.launch(sbt, dimensions=(ray_count,), params=params, stream=stream)
    stream.synchronize()
    return roots, root_t, residuals, valid, overflow

def launch_pipeline_forward(pipeline : ox.Pipeline, sbt, gas,bbox_min,bbox_max,camera,
                    global_scale,
                    factor_a,factor_b,color_features,positions,radii,normals,
                    max_prim_slice,iteration,jitter,rnd_sample, supersampling, white_background,
                    hit_prim_idx, sync_launches=True):
    # ray_size=(camera.image_height*camera.image_width*supersampling[0]*supersampling[1],)
    ray_size=(camera.image_width*supersampling[0],camera.image_height*supersampling[1])
    params_tmp = [
        ('u4', 'iteration'),
        ('u4', 'jitter'),
        ('u4', 'rnd_sample'),
        ( 'u4', 'max_prim_slice'),
        ( '3f4', 'bbox_min'),
        ( '3f4', 'bbox_max'),
        ('u4', 'image_width'),
        ('u4', 'image_height'),
        ('3f4', 'cam_eye'),
        ('3f4', 'cam_u'),
        ('3f4', 'cam_v'),
        ('3f4', 'cam_w'),
        ('f4', 'cam_tan_half_fovx'),
        ('f4', 'cam_tan_half_fovy'),
        ('f4', 'principal_point_x'),
        ('f4', 'principal_point_y'),
        ( 'f4', 'global_scale'),
        ( 'u8', 'factor_a'),
        ( 'u8', 'factor_b'),
        ( 'u8', 'color_features'),
        ( 'u8', 'positions'),
        ( 'u8', 'radii'),
        ( 'u8', 'normals'),
        ( 'u8', 'hit_prim_idx'),
        ( 'u8', 'ray_colors'),
        ( 'u8', 'ray_transmittance'),
        ( 'u8', 'ray_entropy'),
        ( 'u8', 'ray_entropy_pg1'),
        ( 'u8', 'handle'),
        ( 'u8', 'max_gaussians_exceeded'),
        ( 'u4', 'white_background')
    ]

    params = ox.LaunchParamsRecord(names=[p[1] for p in params_tmp],
                                formats=[p[0] for p in params_tmp])
    params['iteration'] = iteration
    params['jitter'] = jitter
    params['rnd_sample'] = rnd_sample
    params['max_prim_slice'] = max_prim_slice
    params['bbox_min'] = bbox_min.get()
    params['bbox_max'] = bbox_max.get()
    params['image_width'] = camera.image_width*supersampling[0]
    params['image_height'] = camera.image_height*supersampling[1]
    params['cam_eye'] = cp.from_dlpack(to_dlpack(camera.camera_center)).get()
    params['cam_u'] = cp.from_dlpack(to_dlpack(camera.world_view_transform[:3, 0])).get()
    params['cam_v'] = cp.from_dlpack(to_dlpack(camera.world_view_transform[:3, 1])).get()
    params['cam_w'] = cp.from_dlpack(to_dlpack(camera.world_view_transform[:3, 2])).get()

    # params['cam_tan_half_fov'] = cp.array([cp.tan(camera.FoVx / 2), cp.tan(camera.FoVy / 2)]).get()
    params['cam_tan_half_fovx'] = math.tan(camera.FoVx / 2)
    params['cam_tan_half_fovy'] = math.tan(camera.FoVy / 2)
    
    params['principal_point_x'] = camera.Px
    params['principal_point_y'] = camera.Py

    params['global_scale'] = global_scale.item()

    params['factor_a'] = factor_a.data.ptr
    params['factor_b'] = factor_b.data.ptr
    params['normals'] = normals.data.ptr
    params['color_features'] = color_features.data.ptr
    params['positions'] = positions.data.ptr
    params['radii'] = radii.data.ptr

    params['hit_prim_idx'] = hit_prim_idx.data.ptr

    cp_ray_colors=cp.zeros((ray_size[0]*ray_size[1],3), dtype=cp.float32)
    params['ray_colors']=cp_ray_colors.data.ptr
    cp_ray_transmittance=cp.ones((ray_size[0]*ray_size[1]), dtype=cp.float32)
    params['ray_transmittance']=cp_ray_transmittance.data.ptr
    cp_ray_entropy=cp.zeros((ray_size[0]*ray_size[1]), dtype=cp.float32)
    params['ray_entropy']=cp_ray_entropy.data.ptr
    cp_ray_entropy_pg1=cp.zeros((ray_size[0]*ray_size[1]), dtype=cp.float32)
    params['ray_entropy_pg1']=cp_ray_entropy_pg1.data.ptr

    params['handle'] = gas.handle

    cp_max_gaussians_exceed = cp.zeros((1), dtype=cp.int32)
    params['max_gaussians_exceeded'] = cp_max_gaussians_exceed.data.ptr

    if white_background:
        params['white_background'] = 1
    else:
        params['white_background'] = 0

    if sync_launches:
        stream = cp.cuda.Stream()
    else:
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    pipeline.launch(sbt, dimensions=ray_size, params=params, stream=stream)
    if sync_launches:
        stream.synchronize()

    
    if getattr(launch_pipeline_forward, "debug_max_gaussians_exceeded", False):
        exceeded = int(cp_max_gaussians_exceed[0].get())
        if exceeded > 0:
            print("max_gaussians_exceeded", exceeded, flush=True)

    return cp_ray_colors, cp_ray_transmittance, cp_ray_entropy, cp_ray_entropy_pg1

##################################################################

def launch_pipeline_backward(pipeline : ox.Pipeline, sbt, gas,bbox_min,bbox_max,camera,
                             global_scale,
                             factor_a,color_features,positions,radii,factor_b,normals,
                             ray_colors,ray_transmittance,dloss_dray_colors,dloss_dray_transmittance,ray_entropy_pg1,dloss_dray_entropy,
                             max_prim_slice,iteration,jitter,rnd_sample,supersampling,
                             hit_prim_idx, sync_launches=True, use_transmittance_grad=True, use_entropy_grad=True,
                             atomic_grad_mask=0x7f):
    # ray_size=(camera.image_height*camera.image_width*supersampling[0]*supersampling[1],)
    ray_size=(camera.image_width*supersampling[0],camera.image_height*supersampling[1])
    params_tmp = [
        ('u4', 'iteration'),
        ('u4', 'jitter'),
        ('u4', 'rnd_sample'),
        ( 'u4', 'max_prim_slice'),
        ( '3f4', 'bbox_min'),
        ( '3f4', 'bbox_max'),
        ('u4', 'image_width'),
        ('u4', 'image_height'),
        ('3f4', 'cam_eye'),
        ('3f4', 'cam_u'),
        ('3f4', 'cam_v'),
        ('3f4', 'cam_w'),
        ('f4', 'cam_tan_half_fovx'),
        ('f4', 'cam_tan_half_fovy'),
        ('f4', 'principal_point_x'),
        ('f4', 'principal_point_y'),
        ( 'f4', 'global_scale'),
        ( 'u8', 'factor_a'),
        ( 'u8', 'factor_b'),
        ( 'u8', 'color_features'),
        ( 'u8', 'positions'),
        ( 'u8', 'radii'),
        ( 'u8', 'normals'),
        ( 'u8', 'hit_prim_idx'),
        ( 'u8', 'ray_colors'),
        ( 'u8', 'ray_transmittance'),
        ( 'u8', 'dloss_dray_colors'),
        ( 'u8', 'dloss_dray_transmittance'),
        ( 'u4', 'use_transmittance_grad'),
        ( 'u8', 'ray_entropy_pg1'),
        ( 'u8', 'dloss_dray_entropy'),
        ( 'u4', 'use_entropy_grad'),
        ( 'u4', 'atomic_grad_mask'),
        ( 'u8', 'global_scale_grad'),
        ( 'u8', 'factor_a_grad'),
        ( 'u8', 'factor_b_grad'),
        ( 'u8', 'color_features_grad'),
        ( 'u8', 'positions_grad'),
        ( 'u8', 'radii_grad'),
        ( 'u8', 'normals_grad'),
        ( 'u8', 'handle')
    ]

    params = ox.LaunchParamsRecord(names=[p[1] for p in params_tmp],
                                formats=[p[0] for p in params_tmp])
    params['iteration'] = iteration
    params['jitter'] = jitter
    params['rnd_sample'] = rnd_sample
    params['max_prim_slice'] = max_prim_slice
    params['bbox_min'] = bbox_min.get()
    params['bbox_max'] = bbox_max.get()
    params['image_width'] = camera.image_width*supersampling[0]
    params['image_height'] = camera.image_height*supersampling[1]
    params['cam_eye'] = cp.from_dlpack(to_dlpack(camera.camera_center)).get()
    params['cam_u'] = cp.from_dlpack(to_dlpack(camera.world_view_transform[:3, 0])).get()
    params['cam_v'] = cp.from_dlpack(to_dlpack(camera.world_view_transform[:3, 1])).get()
    params['cam_w'] = cp.from_dlpack(to_dlpack(camera.world_view_transform[:3, 2])).get()

    # params['cam_tan_half_fov'] = cp.array([cp.tan(camera.FoVx / 2), cp.tan(camera.FoVy / 2)]).get()
    params['cam_tan_half_fovx'] = math.tan(camera.FoVx / 2)
    params['cam_tan_half_fovy'] = math.tan(camera.FoVy / 2)

    params['principal_point_x'] = camera.Px
    params['principal_point_y'] = camera.Py
    
    params['global_scale'] = global_scale.item()

    params['factor_a'] = factor_a.data.ptr
    params['factor_b'] = factor_b.data.ptr
    params['color_features'] = color_features.data.ptr
    params['positions'] = positions.data.ptr
    params['radii'] = radii.data.ptr
    params['normals'] = normals.data.ptr

    # hit_prim_idx=cp.zeros((ray_size[0]*max_prim_slice), dtype=cp.int32)
    
    params['hit_prim_idx'] = hit_prim_idx.data.ptr

    params['ray_colors']=ray_colors.data.ptr
    params['ray_transmittance']=ray_transmittance.data.ptr
    params['dloss_dray_colors']=dloss_dray_colors.data.ptr
    params['dloss_dray_transmittance']=dloss_dray_transmittance.data.ptr
    params['use_transmittance_grad'] = 1 if use_transmittance_grad else 0
    params['ray_entropy_pg1']=ray_entropy_pg1.data.ptr
    params['dloss_dray_entropy']=dloss_dray_entropy.data.ptr
    params['use_entropy_grad'] = 1 if use_entropy_grad else 0
    params['atomic_grad_mask'] = int(atomic_grad_mask)

    global_scale_grad=cp.zeros((1), dtype=cp.float32)
    params['global_scale_grad'] = global_scale_grad.data.ptr
    factor_a_grad=cp.zeros((factor_a.shape[0]), dtype=cp.float32)
    params['factor_a_grad']=factor_a_grad.data.ptr
    factor_b_grad=cp.zeros((factor_b.shape[0]), dtype=cp.float32)
    params['factor_b_grad']=factor_b_grad.data.ptr
    color_features_grad=cp.zeros((positions.shape[0],3), dtype=cp.float32)
    params['color_features_grad']=color_features_grad.data.ptr
    positions_grad=cp.zeros((positions.shape[0],3), dtype=cp.float32)
    radii_grad=cp.zeros((radii.shape[0]), dtype=cp.float32)
    params['positions_grad']=positions_grad.data.ptr
    params['radii_grad']=radii_grad.data.ptr

    normals_grad=cp.zeros((normals.shape[0],3), dtype=cp.float32)
    params['normals_grad']=normals_grad.data.ptr

    params['handle'] = gas.handle

    if sync_launches:
        stream = cp.cuda.Stream()
    else:
        stream = cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)
    pipeline.launch(sbt, dimensions=ray_size, params=params, stream=stream)
    if sync_launches:
        stream.synchronize()

    return factor_a_grad,factor_b_grad,color_features_grad,positions_grad,radii_grad,normals_grad,global_scale_grad
##################################################################

def launch_pipeline_test(pipeline : ox.Pipeline, sbt, gas,bbox_min,bbox_max,camera,global_scale,
                    color_features,positions, factor_a, factor_b,
                    radii,normals,
                    max_prim_slice,rnd_sample,supersampling,white_background,hit_prim_idx,
                    return_transmittance=False, return_stats=False):
    # ray_size=(camera.image_height*camera.image_width*supersampling[0]*supersampling[1],)
    ray_size=(camera.image_width*supersampling[0],camera.image_height*supersampling[1])
    params_tmp = [
        ( 'u4', 'rnd_sample'),
        ( 'u4', 'max_prim_slice'),
        ( '3f4', 'bbox_min'),
        ( '3f4', 'bbox_max'),
        ('u4', 'image_width'),
        ('u4', 'image_height'),
        ('3f4', 'cam_eye'),
        ('3f4', 'cam_u'),
        ('3f4', 'cam_v'),
        ('3f4', 'cam_w'),
        ('f4', 'cam_tan_half_fovx'),
        ('f4', 'cam_tan_half_fovy'),
        ('f4', 'principal_point_x'),
        ('f4', 'principal_point_y'),
        ( 'f4', 'global_scale'),
        ( 'u8', 'factor_a'),
        ( 'u8', 'factor_b'),
        ( 'u8', 'color_features'),
        ( 'u8', 'positions'),
        ( 'u8', 'radii'),
        ( 'u8', 'normals'),
        ( 'u8', 'hit_prim_idx'),
        ( 'u8', 'ray_colors'),
        ( 'u8', 'ray_transmittance'),
        ( 'u8','number_of_gaussians_per_ray'),
        ( 'u8','number_of_gaussians_per_slab'),
        ('u8', 'histogram'),
        ( 'u8', 'handle'),
        ( 'u4', 'white_background')
    ]

    params = ox.LaunchParamsRecord(names=[p[1] for p in params_tmp],
                                formats=[p[0] for p in params_tmp])
    params['rnd_sample'] = rnd_sample
    params['max_prim_slice'] = max_prim_slice
    params['bbox_min'] = bbox_min.get()
    params['bbox_max'] = bbox_max.get()
    params['image_width'] = camera.image_width*supersampling[0]
    params['image_height'] = camera.image_height*supersampling[1]
    params['cam_eye'] = cp.from_dlpack(to_dlpack(camera.camera_center)).get()
    params['cam_u'] = cp.from_dlpack(to_dlpack(camera.world_view_transform[:3, 0])).get()
    params['cam_v'] = cp.from_dlpack(to_dlpack(camera.world_view_transform[:3, 1])).get()
    params['cam_w'] = cp.from_dlpack(to_dlpack(camera.world_view_transform[:3, 2])).get()
    
    # params['cam_tan_half_fov'] =  cp.array([cp.tan(camera.FoVx / 2), cp.tan(camera.FoVy / 2)]).get()
    params['cam_tan_half_fovx'] = math.tan(camera.FoVx / 2)
    params['cam_tan_half_fovy'] = math.tan(camera.FoVy / 2)


    params['principal_point_x'] = camera.Px
    params['principal_point_y'] = camera.Py
    
    params['global_scale'] = global_scale.item()
    params['color_features'] = color_features.data.ptr
    params['positions'] = positions.data.ptr
    params['factor_a'] = factor_a.data.ptr
    params['factor_b'] = factor_b.data.ptr
    params['radii'] = radii.data.ptr
    params['normals'] = normals.data.ptr

    params['hit_prim_idx'] = hit_prim_idx.data.ptr
    
    ray_colors=cp.zeros((ray_size[0]*ray_size[1],3), dtype=cp.float32)
    params['ray_colors']=ray_colors.data.ptr

    ray_transmittance=cp.ones((ray_size[0]*ray_size[1],), dtype=cp.float32)
    params['ray_transmittance']=ray_transmittance.data.ptr
    
    number_of_gaussians_per_ray=cp.zeros((ray_size[0]*ray_size[1],), dtype=cp.int32)
    params['number_of_gaussians_per_ray']=number_of_gaussians_per_ray.data.ptr
    
    number_of_slab_per_ray=cp.zeros((ray_size[0]*ray_size[1],), dtype=cp.int32)
    params['number_of_gaussians_per_slab']=number_of_slab_per_ray.data.ptr
    
    histogram=cp.zeros((100,), dtype=cp.int32)
    params['histogram']=histogram.data.ptr

    params['handle'] = gas.handle

    if white_background:
        params['white_background'] = 1
    else:
        params['white_background'] = 0
    
    stream = cp.cuda.Stream()
    
    pipeline.launch(sbt, dimensions=ray_size, params=params, stream=stream)
    stream.synchronize()
    if return_stats:
        stats = {
            "number_of_gaussians_per_ray": number_of_gaussians_per_ray,
            "number_of_slab_per_ray": number_of_slab_per_ray,
            "histogram": histogram,
        }
        if return_transmittance:
            return ray_colors, ray_transmittance, stats
        return ray_colors, stats
    if return_transmittance:
        return ray_colors, ray_transmittance
    return ray_colors
