from optix_raycasting import optix_utils as u_ox
import cupy as cp
import numpy as np
import torch
from utils import general_utils as utilities
from PIL import Image
import glfw
from types import SimpleNamespace
from pathlib import Path
from torch.utils.dlpack import to_dlpack
from gui_utils.cupy_gui_util import abs_diff_kernel, copy_kernel, copy_normalize_depth_kernel, compose_neural_background_kernel
from gui_utils.loaders import _parse_available_iterations

# Compile the same view-dependent color kernel used by RayGaussX GUI.
with open('optix_raycasting/cuda_train/forward/vec_math.h') as f:
    code = f.read()
with open('utils/sh_utils.cu') as f:
    code += f.read()
cupy_module = cp.RawModule(code=code)
cuda_sh_gui = cupy_module.get_function('gui_sh')


def compute_cupy_rgb(camera_center, cupy_positions, cupy_color_features,
                     cp_sph_gauss_features, cp_bandwidth_sharpness, cp_lobe_axis,
                     num_sph_gauss, degree_sh, num_prim, max_sh_degree, max_sg_display):
    max_num_sh = (int(max_sh_degree) + 1) ** 2
    num_points = int(num_prim)
    block_size = 128
    num_blocks = (num_points + block_size - 1) // block_size

    cupy_camera_center = cp.array(camera_center, dtype=cp.float32)
    cp_colors_rgb = cp.zeros((num_points, 3), dtype=cp.float32)

    cuda_sh_gui(
        (num_blocks,),
        (block_size,),
        (
            cupy_camera_center,
            cupy_positions,
            cupy_color_features,
            cp_sph_gauss_features,
            cp_bandwidth_sharpness,
            cp_lobe_axis,
            int(num_sph_gauss),
            int(degree_sh),
            num_points,
            max_num_sh,
            int(max_sg_display),
            cp_colors_rgb,
        ),
    )
    return cp_colors_rgb


def _ensure_pre_ctx(state):
    if getattr(state, "pre_ctx", None) is None:
        state.pre_ctx = SimpleNamespace()
    if getattr(state, "cp_rgb", None) is None:
        state.cp_rgb = None


def _get_global_scale(pointcloud):
    gs = pointcloud.get_global_scale().item()
    try:
        return float(gs.item())
    except AttributeError:
        return float(gs)


def _load_hrbf_to_gpu(pointcloud):
    """
    Expected HRBF get_data() output:
        positions, factor_a, radii, factor_b, normals,
        color_features, sph_gauss_features, bandwidth_sharpness, lobe_axis
    """
    positions, factor_a, radii, factor_b, normals, color_features, \
        sph_gauss_features, bandwidth_sharpness, lobe_axis = pointcloud.get_data()

    cp_positions, cp_factor_a, cp_radii, cp_factor_b, cp_normals, \
        cp_color_features, cp_sph_gauss_features, cp_bandwidth_sharpness, cp_lobe_axis = utilities.torch2cupy(
            positions,
            factor_a,
            radii,
            factor_b,
            normals,
            color_features.reshape(-1),
            sph_gauss_features.reshape(-1),
            bandwidth_sharpness.reshape(-1),
            lobe_axis.reshape(-1),
        )

    # HRBF support radius is scalar per primitive.
    if cp_radii.ndim == 2 and cp_radii.shape[1] == 1:
        cp_radii = cp_radii[:, 0]

    cp_bboxes = u_ox.compute_spheres_bbox(cp_positions, cp_radii)
    if cp_bboxes.shape[0] == 0:
        bb_min = cp.array([0, 0, 0], dtype=cp.float32)
        bb_max = cp.array([0, 0, 0], dtype=cp.float32)
    else:
        bb_min = cp_bboxes[:, :3].min(axis=0)
        bb_max = cp_bboxes[:, 3:].max(axis=0)

    return {
        "positions": cp_positions,
        "factor_a": cp_factor_a,
        "radii": cp_radii,
        "factor_b": cp_factor_b,
        "normals": cp_normals,
        "color_features": cp_color_features,
        "sph_gauss_features": cp_sph_gauss_features,
        "bandwidth_sharpness": cp_bandwidth_sharpness,
        "lobe_axis": cp_lobe_axis,
        "bboxes": cp_bboxes,
        "bb_min": bb_min,
        "bb_max": bb_max,
        "degree_sh": int(np.sqrt(color_features.shape[2]).item() - 1),
        "num_sg": int(sph_gauss_features.shape[2]),
        "num_prim": int(cp_positions.shape[0]),
        "global_scale": _get_global_scale(pointcloud),
    }


def _make_point_dataset(positions, colors, radii):
    cp_positions = cp.ascontiguousarray(cp.asarray(positions, dtype=cp.float32))
    cp_colors = cp.ascontiguousarray(cp.asarray(colors, dtype=cp.float32).reshape(-1, 3))
    cp_radii = cp.ascontiguousarray(cp.asarray(radii, dtype=cp.float32).reshape(-1))
    cp_bboxes = u_ox.compute_spheres_bbox(cp_positions, cp_radii)
    return SimpleNamespace(
        positions=cp_positions,
        colors=cp_colors,
        radii=cp_radii,
        bboxes=cp_bboxes,
        gas=None,
    )


def _load_chamfer_point_datasets(state, data_init, bbox_min, bbox_max):
    state.point_datasets = {}
    diag = max(float(np.linalg.norm(bbox_max - bbox_min)), 1e-6)
    base_radius = diag * 0.006

    for source_id, key in ((1, "reference"), (2, "prediction")):
        payload = data_init.get("chamfer_point_clouds", {}).get(key)
        if payload is None:
            continue
        positions = payload["positions"]
        colors = payload["colors"]
        radii = np.full((positions.shape[0],), base_radius, dtype=np.float32)
        state.point_datasets[source_id] = _make_point_dataset(positions, colors, radii)


def refresh_model_point_dataset(state):
    if getattr(state, "pre_ctx", None) is None or getattr(state, "cp_rgb", None) is None:
        return
    positions = state.pre_ctx.positions
    radii = state.pre_ctx.radii
    colors = state.cp_rgb
    grown_iterations = getattr(state.pointcloud, "grown_iterations", None)
    has_grown_labels = (
        grown_iterations is not None
        and len(grown_iterations) == int(positions.shape[0])
    )
    mode = getattr(state, "grown_point_display_mode", "all")
    if has_grown_labels:
        grown_mask = cp.asarray(grown_iterations.detach().cpu().numpy() > 0)
        if mode == "grown_only":
            positions = cp.ascontiguousarray(positions[grown_mask])
            radii = cp.ascontiguousarray(radii[grown_mask])
            colors = cp.ascontiguousarray(colors[grown_mask])
        elif mode == "base_only":
            base_mask = ~grown_mask
            positions = cp.ascontiguousarray(positions[base_mask])
            radii = cp.ascontiguousarray(radii[base_mask])
            colors = cp.ascontiguousarray(colors[base_mask])
        elif mode == "all_highlight" or getattr(state, "highlight_grown_points", False):
            colors = cp.array(state.cp_rgb, copy=True)
            colors[grown_mask] = cp.array([1.0, 0.0, 1.0], dtype=cp.float32)
    elif mode == "grown_only":
        positions = cp.empty((0, 3), dtype=cp.float32)
        radii = cp.empty((0,), dtype=cp.float32)
        colors = cp.empty((0, 3), dtype=cp.float32)

    # A deterministic stride keeps the diagnostic subset stable across live
    # checkpoints while avoiding an unreadable cloud of millions of spheres.
    point_count = int(positions.shape[0])
    max_count = max(100, int(getattr(state, "point_max_count", 10000)))
    if point_count > max_count:
        stride = int(np.ceil(point_count / float(max_count)))
        indices = cp.arange(0, point_count, stride, dtype=cp.int64)[:max_count]
        positions = cp.ascontiguousarray(positions[indices])
        radii = cp.ascontiguousarray(radii[indices])
        colors = cp.ascontiguousarray(colors[indices])

    if bool(getattr(state, "point_color_by_radius", False)) and int(radii.shape[0]) > 0:
        log_radii = cp.log(cp.maximum(radii, cp.float32(1e-8)))
        low, high = cp.quantile(log_radii, cp.asarray([0.05, 0.95], dtype=cp.float32))
        normalized = cp.clip((log_radii - low) / cp.maximum(high - low, cp.float32(1e-8)), 0.0, 1.0)
        colors = cp.stack(
            (normalized, 1.0 - cp.abs(2.0 * normalized - 1.0), 1.0 - normalized),
            axis=1,
        ).astype(cp.float32)

    if int(positions.shape[0]) > 0:
        bboxes = u_ox.compute_spheres_bbox(positions, radii)
    else:
        bboxes = cp.empty((0, 6), dtype=cp.float32)
    state.point_datasets[0] = SimpleNamespace(
        positions=positions,
        colors=colors,
        radii=radii,
        bboxes=bboxes,
        gas=None,
    )


def set_point_render_source(state, source):
    if getattr(state, "point_datasets", None) is None:
        state.point_datasets = {}
    if source not in state.point_datasets:
        source = 0
    dataset = state.point_datasets.get(source)
    if dataset is None:
        state.params.point_count = np.uint32(0)
        state.params.point_positions = 0
        state.params.point_radii = 0
        state.params.point_colors = 0
        state.params.point_trav_handle = 0
        return

    if int(dataset.positions.shape[0]) == 0:
        state.point_source = int(source)
        state.params.point_source = np.uint32(source)
        state.params.point_count = np.uint32(0)
        state.params.point_positions = 0
        state.params.point_radii = 0
        state.params.point_colors = 0
        state.params.point_trav_handle = 0
        return

    if dataset.gas is None:
        dataset.gas = u_ox.create_acceleration_structure(state.ctx, dataset.bboxes)

    state.point_source = int(source)
    state.params.point_source = np.uint32(source)
    state.params.point_count = np.uint32(dataset.positions.shape[0])
    state.params.point_positions = dataset.positions.data.ptr
    state.params.point_radii = dataset.radii.data.ptr
    state.params.point_colors = dataset.colors.data.ptr
    state.params.point_trav_handle = dataset.gas.handle
    labels = {
        0: "Model supports: learned/view-dependent model colors with simple sphere shading.",
        1: "Chamfer reference/s2d: RGB error colors from eval PLY, flat colors matching CloudCompare.",
        2: "Chamfer prediction/d2s: RGB error colors from eval PLY, flat colors matching CloudCompare.",
    }
    print(
        f"Point display source: {labels.get(source, 'unknown')} "
        f"Count={int(dataset.positions.shape[0])}. "
        "Chamfer colors: white->red valid error, green outlier, blue outside eval mask/bounds."
    )


def commit_hrbf_gpu_data(state, gpu):
    """Install HRBF GPU buffers in params, rebuild GAS/SBTs, and refresh view-dependent RGB."""
    _ensure_pre_ctx(state)
    params = state.params
    pre_ctx = state.pre_ctx

    # Keep original buffers alive and stable.
    pre_ctx.positions = gpu["positions"]
    pre_ctx.factor_a = gpu["factor_a"]
    pre_ctx.radii = gpu["radii"]
    pre_ctx.factor_b = gpu["factor_b"]
    pre_ctx.normals = gpu["normals"]
    pre_ctx.color_features = gpu["color_features"]
    pre_ctx.sph_gauss_features = gpu["sph_gauss_features"]
    pre_ctx.bandwidth_sharpness = gpu["bandwidth_sharpness"]
    pre_ctx.lobe_axis = gpu["lobe_axis"]
    pre_ctx.degree_sh = gpu["degree_sh"]
    pre_ctx.max_sh_degree = gpu["degree_sh"]
    pre_ctx.num_sg = gpu["num_sg"]
    pre_ctx.max_sg_display = gpu["num_sg"]

    # Params metadata.
    bbox_min = gpu["bb_min"].get()
    bbox_max = gpu["bb_max"].get()
    params.bbox_min = bbox_min
    params.bbox_max = bbox_max
    params.num_prim = np.uint32(gpu["num_prim"])
    params.degree_sh = np.uint32(gpu["degree_sh"])
    params.max_sh_degree = np.uint32(gpu["degree_sh"])
    params.num_sg = np.uint32(gpu["num_sg"])
    params.max_sg_display = np.uint32(gpu["num_sg"])

    # HRBF buffers.
    params.factor_a = gpu["factor_a"].data.ptr
    params.factor_b = gpu["factor_b"].data.ptr
    params.global_scale = np.float32(gpu["global_scale"])
    state.implicit_slice_extent = max(float(np.linalg.norm(bbox_max - bbox_min)), 1e-3)
    state.implicit_slice_offset = float(
        np.clip(state.implicit_slice_offset, -state.implicit_slice_extent, state.implicit_slice_extent)
    )
    params.implicit_slice_offset = np.float32(state.implicit_slice_offset)
    params.implicit_slice_color_scale = np.float32(state.implicit_slice_color_scale)
    params.implicit_slice_overlay = np.uint32(1 if state.implicit_slice_overlay else 0)
    params.support_point_scale = np.float32(state.support_point_scale)
    params.support_point_color_mode = np.uint32(state.support_point_color_mode)
    params.point_overlay_enabled = np.uint32(1 if state.point_overlay_enabled else 0)
    params.point_radius_scale = np.float32(state.point_radius_scale)
    params.positions = gpu["positions"].data.ptr
    params.radii = gpu["radii"].data.ptr
    params.normals = gpu["normals"].data.ptr

    # Original color basis buffers, used by compute_cupy_rgb.
    params.sph_gauss_features = gpu["sph_gauss_features"].data.ptr
    params.bandwidth_sharpness = gpu["bandwidth_sharpness"].data.ptr
    params.lobe_axis = gpu["lobe_axis"].data.ptr

    # Recompute view-dependent RGB and store it in params.color_features.
    update_rgb_for_current_view(state)
    refresh_model_point_dataset(state)

    # Build / update GAS once. Both pipelines use the same traversable.
    state.gas = u_ox.create_acceleration_structure(state.ctx, gpu["bboxes"])
    params.trav_handle = state.gas.handle

    # Create SBTs for both render modes.
    # Volume pipeline.
    if hasattr(state, "program_grps_volume") and state.program_grps_volume is not None:
        state.sbt_volume = u_ox.create_sbt(
            program_grps=state.program_grps_volume,
            positions=gpu["positions"],
            radii=gpu["radii"],
            beta_vec=gpu["normals"],
        )

    # First-hit pipeline.
    if hasattr(state, "program_grps_first_hit") and state.program_grps_first_hit is not None:
        state.sbt_first_hit = u_ox.create_sbt(
            program_grps=state.program_grps_first_hit,
            positions=gpu["positions"],
            radii=gpu["radii"],
            beta_vec=gpu["normals"],
        )

    if hasattr(state, "program_grps_points") and state.program_grps_points is not None:
        state.sbt_points = u_ox.create_sbt(
            program_grps=state.program_grps_points,
            positions=gpu["positions"],
            radii=gpu["radii"],
            beta_vec=gpu["normals"],
        )

    # Fallback for old single-pipeline setup.
    if not hasattr(state, "sbt_volume") or state.sbt_volume is None:
        state.sbt_volume = u_ox.create_sbt(
            program_grps=state.program_grps,
            positions=gpu["positions"],
            radii=gpu["radii"],
            beta_vec=gpu["normals"],
        )

    # Select currently active pipeline/SBT.
    if hasattr(state, "set_render_mode"):
        state.set_render_mode(state.render_mode)
    else:
        state.sbt = state.sbt_volume

    set_point_render_source(state, getattr(state, "point_source", 0))


def update_rgb_for_current_view(state):
    """Re-evaluate SH/SG colors for current camera and store the RGB pointer in params.color_features."""
    _ensure_pre_ctx(state)
    params = state.params
    pre_ctx = state.pre_ctx

    state.cp_rgb = compute_cupy_rgb(
        params.eye,
        pre_ctx.positions,
        pre_ctx.color_features,
        pre_ctx.sph_gauss_features,
        pre_ctx.bandwidth_sharpness,
        pre_ctx.lobe_axis,
        pre_ctx.num_sg,
        pre_ctx.degree_sh,
        params.num_prim,
        pre_ctx.max_sh_degree,
        pre_ctx.max_sg_display,
    )
    # CUDA GUI still calls this field color_features, but it now points to evaluated RGB.
    params.color_features = state.cp_rgb.data.ptr
    if (
        getattr(state, "point_source", 0) == 0
        and (
            getattr(state, "render_mode", None) == "support_points"
            or getattr(state, "point_overlay_enabled", False)
        )
    ):
        refresh_model_point_dataset(state)
        set_point_render_source(state, 0)


# Backwards-compatible name if gui.py still imports update_rgb.
def update_rgb(state):
    update_rgb_for_current_view(state)


def update_neural_background_for_current_view(state):
    if getattr(state, "neural_background_model", None) is None:
        return

    params = state.params
    width = int(params.width)
    height = int(params.height)
    u = torch.as_tensor(params.u, device="cuda", dtype=torch.float32)
    v = torch.as_tensor(params.v, device="cuda", dtype=torch.float32)
    w = torch.as_tensor(params.w, device="cuda", dtype=torch.float32)

    ys, xs = torch.meshgrid(
        torch.arange(height, device="cuda", dtype=torch.float32),
        torch.arange(width, device="cuda", dtype=torch.float32),
        indexing="ij",
    )
    idx_x = (xs + 0.5) / float(width)
    idx_y = (ys + 0.5) / float(height)
    pixel = 2.0 * torch.stack((idx_x, idx_y), dim=-1) - 1.0
    dirs = pixel[..., 0:1] * u + pixel[..., 1:2] * v + w
    dirs = torch.nn.functional.normalize(dirs, dim=-1).reshape(-1, 3)
    origins = torch.as_tensor(params.eye, device="cuda", dtype=torch.float32).view(1, 3).expand_as(dirs)

    chunks = []
    with torch.no_grad():
        for start in range(0, dirs.shape[0], 65536):
            chunks.append(state.neural_background_model(dirs[start:start + 65536], origins[start:start + 65536]))
        bg = torch.cat(chunks, dim=0).contiguous()
    state.cp_neural_background_rgb = cp.from_dlpack(to_dlpack(bg))


#------------------------------------------------------------------------------
# Helper functions
#------------------------------------------------------------------------------
def init_launch_params(state):
    state.params.frame_buffer = 0
    state.params.subframe_index = 0
    state.params.point_overlay_enabled = np.uint32(0)
    state.params.point_source = np.uint32(0)
    state.params.point_count = np.uint32(0)
    state.params.point_radius_scale = np.float32(state.point_radius_scale)
    state.params.point_positions = 0
    state.params.point_radii = 0
    state.params.point_colors = 0
    state.params.point_trav_handle = 0


def _refresh_available_iterations(state):
    if not getattr(state, "path_available_iterations", None):
        return

    available_iterations = _parse_available_iterations(Path(state.path_available_iterations), state.log)
    if not available_iterations:
        return

    old_max_iteration = state.max_iteration
    state.available_iterations = available_iterations
    state.min_iteration = min(available_iterations)
    state.max_iteration = max(available_iterations)
    if state.added_before_iter == old_max_iteration:
        state.added_before_iter = state.max_iteration
    else:
        state.added_before_iter = min(state.added_before_iter, state.max_iteration)


def _load_checkpoint_iteration(state, iteration):
    if state.current_iteration == iteration:
        return False

    try:
        state.pointcloud.restore_model(iteration=iteration, checkpoint_folder=state.path_available_iterations)
    except Exception as exc:
        if state.log:
            state.log.warning("Could not load checkpoint iteration %s yet: %s", iteration, exc)
        return False

    gpu = _load_hrbf_to_gpu(state.pointcloud)
    background_payload = getattr(state.pointcloud, "background_payload", None)
    if background_payload:
        from utils.neural_background import load_background_from_payload
        state.neural_background_model = load_background_from_payload(background_payload, torch.device("cuda"))
        if state.neural_background_model is not None:
            state.neural_background_model.eval()
            state.params.transmittance_buffer = state.transmittance_buffer.data.ptr
            state.cp_neural_background_rgb = None
            update_neural_background_for_current_view(state)
            state.camera_changed = True
        else:
            state.cp_neural_background_rgb = None
            state.params.transmittance_buffer = 0
    else:
        state.neural_background_model = None
        state.cp_neural_background_rgb = None
        state.params.transmittance_buffer = 0

    state.current_iteration = iteration
    state.slider_train_iteration = iteration
    commit_hrbf_gpu_data(state, gpu)
    state.camera_changed = True
    return True


def handle_gaussians_update(state):
    if not getattr(state, "available_iterations", None):
        return

    closest_iteration = min(state.available_iterations, key=lambda x: abs(x - state.slider_train_iteration))
    _load_checkpoint_iteration(state, closest_iteration)


def handle_live_checkpoint_update(state):
    if not getattr(state, "live_mode", False):
        return
    if state.time - state.last_live_poll_time < state.live_refresh:
        return

    state.last_live_poll_time = state.time
    refresh_live_metrics(state)
    _refresh_available_iterations(state)
    if not getattr(state, "available_iterations", None):
        return

    latest_iteration = state.available_iterations[-1]
    _load_checkpoint_iteration(state, latest_iteration)


def refresh_live_metrics(state):
    metrics_path = getattr(state, "live_metrics_path", None)
    if not metrics_path:
        return

    path = Path(metrics_path)
    if not path.exists():
        return

    try:
        mtime = path.stat().st_mtime
        if mtime == getattr(state, "last_metrics_mtime", 0.0):
            return

        lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if len(lines) < 2:
            return

        header = lines[0].split("\t")
        values = lines[-1].split("\t")
        state.live_metrics = dict(zip(header, values))
        state.last_metrics_mtime = mtime
    except Exception as exc:
        if state.log:
            state.log.warning("Could not read live metrics from %s: %s", path, exc)


def _set_camera_from_cam_info(state, cam_info):
    camera = state.camera
    T = cam_info.T
    R = cam_info.R

    camera.eye = -R @ T
    len_look_at = np.dot(state.barycenter - camera.eye, R[:, 2])
    camera.look_at = camera.eye + R[:, 2] * len_look_at
    camera.up = -R[:, 1]
    camera.fov_y = cam_info.FoVy * 180 / np.pi

    params = state.params
    camera.aspect_ratio = params.width / float(params.height)
    params.eye = camera.eye.copy()
    update_rgb_for_current_view(state)

    u, v, w = camera.uvw_frame()
    params.u = u
    params.v = v
    params.w = w
    update_neural_background_for_current_view(state)

    state.trackball.reinitialize_orientation_from_camera()


def _resize_gt_image_to_window(gt_image, width, height):
    if width == gt_image.shape[1] and height == gt_image.shape[0]:
        return gt_image.reshape(-1, 3)

    h = height / gt_image.shape[0]
    w_bis = gt_image.shape[1] * h

    pil = Image.fromarray(gt_image)
    pil = pil.resize((int(w_bis), height), Image.LANCZOS)

    if w_bis > width:
        pil = pil.crop((int((w_bis - width) / 2), 0, int((w_bis + width) / 2), height))
    else:
        new_gt_image = Image.new(pil.mode, (width, height))
        new_gt_image.paste(pil, (int((width - w_bis) / 2), 0))
        pil = new_gt_image

    return np.array(pil.convert("RGB")).reshape(-1, 3)


def handle_test_train_update(state):
    if state.update_train_im:
        state.update_train_im = False
        state.slider_used = True
        train_cam_info = state.train_cam_infos[state.idx_train_im]
        _set_camera_from_cam_info(state, train_cam_info)
        gt_image = state.train_images[state.idx_train_im]
        state.gt_image = cp.array(_resize_gt_image_to_window(gt_image, state.params.width, state.params.height))

    if state.update_test_im:
        state.update_test_im = False
        state.slider_used = True
        test_cam_info = state.test_cam_infos[state.idx_test_im]
        _set_camera_from_cam_info(state, test_cam_info)
        gt_image = state.test_images[state.idx_test_im]
        state.gt_image = cp.array(_resize_gt_image_to_window(gt_image, state.params.width, state.params.height))


def handle_added_gaussians_update(state):
    # HRBF GUI does not use the RayGaussX prims/grown_points path.
    if state.update_added_gaussians:
        state.update_added_gaussians = False
        handle_gaussians_update(state)


def handle_camera_update(state):
    if not state.camera_changed:
        return

    state.slider_used = False
    state.print_error_image = False
    state.print_gt_image = False
    state.log_scale_error = False
    state.camera_changed = False

    camera = state.camera
    params = state.params

    camera.aspect_ratio = params.width / float(params.height)
    params.eye = camera.eye.copy()
    update_rgb_for_current_view(state)

    u, v, w = camera.uvw_frame()
    params.u = u
    params.v = v
    params.w = w
    update_neural_background_for_current_view(state)


def handle_resize(output_buffer, state):
    if not state.resize_dirty:
        return
    state.resize_dirty = False
    output_buffer.resize(state.params.width, state.params.height)
    width = int(state.params.width)
    height = int(state.params.height)
    state.transmittance_buffer = cp.zeros((width * height,), dtype=cp.float32)
    state.params.transmittance_buffer = (
        state.transmittance_buffer.data.ptr
        if getattr(state, "neural_background_model", None) is not None
        else 0
    )
    state.cp_neural_background_rgb = None
    state.camera_changed = True


def update_state(output_buffer, state):
    if state.camera_mode == 1:
        state.camera_changed = state.fp_controls.update()

    if state.gui_mode == 1:
        if state.live_mode:
            handle_live_checkpoint_update(state)
        else:
            handle_gaussians_update(state)
        handle_test_train_update(state)
        handle_added_gaussians_update(state)

    handle_resize(output_buffer, state)
    handle_camera_update(state)


def launch_subframe(output_buffer, state):
    state.hit_overflow.fill(0)
    state.params.frame_buffer = output_buffer.map()

    state.pipeline.launch(
        state.sbt,
        dimensions=state.launch_dimensions,
        params=state.params.handle,
        stream=output_buffer.stream,
    )
    output_buffer.stream.synchronize()
    output_buffer.unmap()

    if (
        getattr(state, "point_overlay_enabled", False)
        and state.render_mode != "support_points"
        and getattr(state, "pipeline_points", None) is not None
        and int(getattr(state.params, "point_count", 0)) > 0
    ):
        state.params.frame_buffer = output_buffer.map()
        state.pipeline_points.launch(
            state.sbt_points,
            dimensions=state.launch_dimensions,
            params=state.params.handle,
            stream=output_buffer.stream,
        )
        output_buffer.stream.synchronize()
        output_buffer.unmap()

    if (
        getattr(state, "neural_background_model", None) is not None
        and state.render_mode == "volume"
        and getattr(state, "cp_neural_background_rgb", None) is not None
    ):
        pbo = output_buffer.map()
        size = int(state.params.width) * int(state.params.height)
        block_size = 256
        grid_size = (size + block_size - 1) // block_size
        compose_neural_background_kernel(
            (grid_size,),
            (block_size,),
            (pbo, state.transmittance_buffer, state.cp_neural_background_rgb, size),
            stream=output_buffer.stream,
        )
        output_buffer.stream.synchronize()
        output_buffer.unmap()

    if state.print_error_image:
        a = output_buffer.map()
        b = state.gt_image
        size = state.params.width * state.params.height
        block_size = 256
        grid_size = (size + block_size - 1) // block_size
        abs_diff_kernel((grid_size,), (block_size,), (a, b, size, state.log_scale_error))
        output_buffer.stream.synchronize()
        output_buffer.unmap()

    if state.print_gt_image:
        pbo = output_buffer.map()
        size = state.params.width * state.params.height
        block_size = 256
        grid_size = (size + block_size - 1) // block_size
        copy_kernel((grid_size,), (block_size,), (pbo, state.gt_image, size))
        output_buffer.stream.synchronize()
        output_buffer.unmap()

    if state.render_mode == "depth":
        pbo = output_buffer.map()
        valid_depth = state.depth_buffer[state.depth_buffer > 0]
        if valid_depth.size > 0:
            min_depth = valid_depth.min().get()
            max_depth = valid_depth.max().get()
            size = state.params.width * state.params.height
            block_size = 256
            grid_size = (size + block_size - 1) // block_size
            copy_normalize_depth_kernel(
                (grid_size,),
                (block_size,),
                (
                    pbo,
                    state.params.depth_buffer_ptr,
                    min_depth,
                    max_depth,
                    state.depth_display_mode,
                    size,
                ),
            )
            output_buffer.stream.synchronize()
        output_buffer.unmap()


def display_subframe(output_buffer, gl_display, window):
    framebuf_res_x, framebuf_res_y = glfw.get_framebuffer_size(window)
    gl_display.display(
        output_buffer.width,
        output_buffer.height,
        framebuf_res_x,
        framebuf_res_y,
        output_buffer.get_pbo(),
    )


def init_camera_state(state, eye=None, look_at=None, up=None, fov_y=None):
    camera = state.camera
    camera.eye = (-2.895067, -0.48323154, 2.7631636)
    if eye is not None:
        camera.eye = eye

    camera.look_at = (0, 0, 0)
    if look_at is not None:
        camera.look_at = look_at

    camera.up = (0, 0, 1)
    if up is not None:
        camera.up = up

    camera.fov_y = 35
    if fov_y is not None:
        camera.fov_y = fov_y

    state.camera_changed = True

    trackball = state.trackball
    trackball.move_speed = 10.0
    trackball.set_reference_frame([1, 0, 0], [0, 1, 0], [0, 0, 1])
    trackball.reinitialize_orientation_from_camera()
