import optix as ox
import cupy as cp
import os
from utils.cuda_utils import optix_nvrtc_compile_flags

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

def create_module(ctx, pipeline_opts, hard_support_3r=True):
    script_dir = os.path.dirname(__file__)
    cuda_src = os.path.join(script_dir, "cuda_extract_impl", "gaussians_aabb.cu")
    compile_opts = ox.ModuleCompileOptions(debug_level=ox.CompileDebugLevel.DEFAULT , opt_level=ox.CompileOptimizationLevel.DEFAULT )
    flags = list(optix_nvrtc_compile_flags(ox))
    if hard_support_3r:
        flags.append("-DHARD_SUPPORT_3R=1")
    module = ox.Module(
        ctx,
        cuda_src,
        compile_opts,
        pipeline_opts,
        compile_flags=flags,
    )
    return module

def create_program_groups(ctx, module):
    raygen_grp = ox.ProgramGroup.create_raygen(ctx, module, "__raygen__rg")
    miss_grps = []
    # miss_grp_ch=ox.ProgramGroup.create_miss(ctx, module, "__miss__ms_ch")
    miss_grp_ah=ox.ProgramGroup.create_miss(ctx, module, "__miss__ms_ah")
    # miss_grps.append(miss_grp_ch)
    miss_grps.append(miss_grp_ah)
    hit_grps = []
    # hit_grp_ch = ox.ProgramGroup.create_hitgroup(ctx, module,
    #                                             entry_function_IS="__intersection__gaussian",
    #                                             entry_function_CH="__closesthit__ch")
    hit_grp_ah = ox.ProgramGroup.create_hitgroup(ctx, module,
                                              entry_function_IS="__intersection__gaussian",
                                              entry_function_AH="__anyhit__ah")
    # hit_grps.append(hit_grp_ch)
    hit_grps.append(hit_grp_ah)
    return [raygen_grp]+miss_grps+hit_grps


def create_pipeline(ctx, program_grps, pipeline_options,debug_level=ox.CompileDebugLevel.DEFAULT):
    link_opts = ox.PipelineLinkOptions(max_trace_depth=1, debug_level=debug_level)

    pipeline = ox.Pipeline(ctx, compile_options=pipeline_options, link_options=link_opts, program_groups=program_grps)
    pipeline.compute_stack_sizes(1,  # max_trace_depth
                                 0,  # max_cc_depth
                                 0)  # max_dc_depth
    return pipeline

def create_sbt(program_grps, positions, radii, beta_vec):
    raygen = ox.SbtRecord(program_grps[0])
    miss = ox.SbtRecord(program_grps[1:2])
    hit = ox.SbtRecord(program_grps[2:3], names=("positions", "radii", "beta_vec"), formats=("u8",) * 3)
    hit["positions"] = positions.data.ptr
    hit["radii"] = radii.data.ptr
    hit["beta_vec"] = beta_vec.data.ptr
    return ox.ShaderBindingTable(raygen_record=raygen, miss_records=miss, hitgroup_records=hit)


def launch_pipeline_implicit_fn(pipeline, sbt, gas, factor_a, delta_z, originx, originy, originz,
                                num_voxels_z, voxel_start_z=0):
    """Evaluate an XYZ block, padding its last OptiX slab to 16 samples."""
    nx, ny = len(originx), len(originy)
    nz = ((num_voxels_z + 15) // 16) * 16
    values = cp.empty((ny, nx, nz), dtype=cp.float32)
    params = ox.LaunchParamsRecord(
        names=("num_voxels_z", "voxel_start_z", "delta_z", "originz", "originx", "originy",
               "factor_a", "implicit_fn_values", "handle"),
        formats=("u4", "u4", "f4", "f4", "u8", "u8", "u8", "u8", "u8"),
    )
    params["num_voxels_z"] = nz
    params["voxel_start_z"] = voxel_start_z
    params["delta_z"] = float(delta_z)
    params["originz"] = float(originz)
    params["originx"] = originx.data.ptr
    params["originy"] = originy.data.ptr
    params["factor_a"] = factor_a.data.ptr
    params["implicit_fn_values"] = values.data.ptr
    params["handle"] = gas.handle

    stream = cp.cuda.get_current_stream()
    pipeline.launch(sbt, dimensions=(nx, ny), params=params, stream=stream)
    stream.synchronize()
    return values.transpose(1, 0, 2)[:, :, :num_voxels_z]
