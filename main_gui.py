import sys, logging
import optix as ox

import argparse
import glfw, imgui
import time
import cupy as cp
import numpy as np

from gui_utils.gui import init_ui, display_stats
from gui_utils.gl_display import GLDisplay
from gui_utils.cuda_output_buffer import CudaOutputBuffer, CudaOutputBufferType, BufferImageFormat
from gui_utils.gui_state import GeometryState
from gui_utils.loaders import load_from_output, load_from_ply
from gui_utils.glfw_callback import mouse_button_callback, cursor_position_callback, window_size_callback, window_iconify_callback, key_callback, scroll_callback
from gui_utils.state_handlers import update_state, launch_subframe, display_subframe

from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Display an HRBF checkpoint or an exported PLY file. "
            "For an output checkpoint, provide -output and -iter. For a PLY file, provide -ply_path."
        )
    )
    parser.add_argument("-output", type=Path, help="Path to output folder")
    parser.add_argument("-iter", type=int, help="Iteration to display")
    parser.add_argument("-ply_path", type=Path, help="Path to an exported HRBF PLY file")
    parser.add_argument("--live", action="store_true", help="Watch the output folder and load the newest checkpoint.")
    parser.add_argument("--live_refresh", type=float, default=2.0, help="Seconds between checkpoint scans in live mode.")
    parser.add_argument(
        "--wait_for_checkpoint",
        action="store_true",
        help="In live mode, wait until the first checkpoint exists instead of failing immediately.",
    )
    parser.add_argument("--width", type=int, default=1500)
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument(
        "--max_prim_slice",
        type=int,
        default=1024,
        help="Maximum support spheres retained per ray slab (match training default).",
    )
    parser.add_argument(
        "--render_mode",
        choices=["volume", "first_hit", "depth", "implicit_slice", "support_points"],
        default="volume",
    )
    parser.add_argument(
        "--surface_shading",
        choices=["color", "neutral", "normals"],
        default="color",
        help="First-hit surface shading: learned color, neutral material, or implicit gradient normals.",
    )
    parser.add_argument("--support_max_count", type=int, default=10000)
    parser.add_argument("--support_radius_scale", type=float, default=3.0)
    parser.add_argument("--support_color_by_radius", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument(
        "--compare_output",
        type=Path,
        help="Optional second output folder to open immediately in side-by-side mode.",
    )

    args = parser.parse_args(argv)

    has_ply = args.ply_path is not None
    has_output = args.output is not None
    has_out_and_iter = has_output and args.iter is not None
    has_live_output = has_output and args.live
    if not (has_ply ^ (has_out_and_iter or has_live_output)):
        parser.error("You must provide either -ply_path or -output with -iter and/or --live")
    if has_ply and args.live:
        parser.error("--live is only supported with -output")
    if args.live_refresh <= 0:
        parser.error("--live_refresh must be positive")

    if args.ply_path is not None:
        args.ply_path = args.ply_path.resolve()
        if not args.ply_path.exists():
            parser.error(f"PLY file not found: {args.ply_path}")

    if args.output is not None:
        args.output = args.output.resolve()
        if not args.output.exists():
            parser.error("The path to the output folder is incorrect")

    if args.compare_output is not None:
        args.compare_output = args.compare_output.resolve()
        if not args.compare_output.exists():
            parser.error("The comparison output folder is incorrect")

    return args


def _wait_for_first_checkpoint(args, logger):
    from gui_utils.loaders import _parse_available_iterations

    models_dir = args.output / "models"
    while True:
        available_iterations = _parse_available_iterations(models_dir, logger)
        if available_iterations:
            if args.iter is None:
                args.iter = available_iterations[-1]
            return
        if not args.wait_for_checkpoint:
            return
        logger.info("Waiting for first checkpoint in %s...", models_dir)
        time.sleep(args.live_refresh)


def _discover_output_folders(root, exclude=None):
    """Return output folder names that contain a config and at least one checkpoint."""
    from gui_utils.loaders import _parse_available_iterations

    root = Path(root)
    excluded = Path(exclude).resolve() if exclude is not None else None
    folders = []
    if not root.exists():
        return folders
    for candidate in sorted(root.iterdir(), key=lambda path: path.name.lower()):
        if not candidate.is_dir() or (excluded is not None and candidate.resolve() == excluded):
            continue
        if not (candidate / "config" / "config.yml").exists():
            continue
        if not _parse_available_iterations(candidate / "models"):
            continue
        folders.append(candidate.name)
    return folders


def _set_render_size(state, width, height):
    """Resize CUDA launch storage while keeping ownership of pointer-backed arrays."""
    width = max(1, int(width))
    height = max(1, int(height))
    if int(state.params.width) == width and int(state.params.height) == height:
        return
    state.params.width = np.uint32(width)
    state.params.height = np.uint32(height)
    state.hit_sphere_idx = cp.zeros(
        (int(state.params.max_prim_slice) * width * height,), dtype=cp.uint32
    )
    state.params.hit_sphere_idx = state.hit_sphere_idx.data.ptr
    state.hit_overflow = cp.zeros((width * height,), dtype=cp.uint32)
    state.params.hit_overflow = state.hit_overflow.data.ptr
    state.depth_buffer = cp.zeros((width * height,), dtype=cp.float32)
    state.params.depth_buffer_ptr = state.depth_buffer.data.ptr
    state.resize_dirty = True
    state.camera_changed = True


def _build_comparison_state(output_dir, target_iteration, args, log, optix_info, width, height):
    output_dir = Path(output_dir).resolve()
    pointcloud, data_init = load_from_output(
        output_dir,
        preload_images=False,
        logger=logging.getLogger(__name__),
    )
    available = data_init["available_iterations"]
    if not available:
        raise RuntimeError(f"No checkpoint found in {output_dir / 'models'}")
    iteration = min(available, key=lambda value: abs(value - int(target_iteration)))
    pointcloud.restore_model(
        iteration=iteration,
        checkpoint_folder=data_init["path_available_iterations"],
    )
    comparison = GeometryState()
    comparison.init_state(
        args.max_prim_slice,
        width,
        height,
        iteration,
        pointcloud,
        data_init,
        log,
        optix_info,
        1,
        render_mode=args.render_mode,
        surface_shading=args.surface_shading,
        live_mode=False,
        live_refresh=args.live_refresh,
    )
    return comparison


def _sync_comparison_state(primary, secondary):
    """Synchronize view controls and select the nearest secondary checkpoint."""
    primary_camera = primary.camera
    secondary_camera = secondary.trackball.camera
    secondary.camera_mode = 0
    camera_changed = (
        not np.allclose(secondary_camera.eye, primary_camera.eye)
        or not np.allclose(secondary_camera.look_at, primary_camera.look_at)
        or not np.allclose(secondary_camera.up, primary_camera.up)
        or abs(float(secondary_camera.fov_y) - float(primary_camera.fov_y)) > 1e-6
    )
    if camera_changed:
        secondary_camera.eye = primary_camera.eye.copy()
        secondary_camera.look_at = primary_camera.look_at.copy()
        secondary_camera.up = primary_camera.up.copy()
        secondary_camera.fov_y = primary_camera.fov_y
        secondary.camera_changed = True

    if secondary.render_mode != primary.render_mode:
        secondary.set_render_mode(primary.render_mode)
    if secondary.surface_shading != primary.surface_shading:
        secondary.set_surface_shading(primary.surface_shading)
    if secondary.depth_display_mode != primary.depth_display_mode:
        secondary.set_depth_display_mode("inverse" if primary.depth_display_mode else "linear")
    if abs(float(secondary.implicit_slice_offset) - float(primary.implicit_slice_offset)) > 1e-6:
        secondary.set_implicit_slice_offset(primary.implicit_slice_offset)
    if abs(float(secondary.implicit_slice_color_scale) - float(primary.implicit_slice_color_scale)) > 1e-6:
        secondary.set_implicit_slice_color_scale(primary.implicit_slice_color_scale)
    if secondary.implicit_slice_overlay != primary.implicit_slice_overlay:
        secondary.set_implicit_slice_overlay(primary.implicit_slice_overlay)
    if secondary.grown_point_display_mode != primary.grown_point_display_mode:
        secondary.set_grown_point_display_mode(primary.grown_point_display_mode)
    if secondary.point_overlay_enabled != primary.point_overlay_enabled:
        secondary.set_point_overlay_enabled(primary.point_overlay_enabled)
    if abs(float(secondary.point_radius_scale) - float(primary.point_radius_scale)) > 1e-6:
        secondary.set_point_radius_scale(primary.point_radius_scale)
    if secondary.support_point_color_mode != primary.support_point_color_mode:
        secondary.set_support_point_color_mode(primary.support_point_color_mode)

    if secondary.available_iterations:
        target = int(primary.current_iteration)
        nearest = min(secondary.available_iterations, key=lambda value: abs(value - target))
        if nearest != secondary.current_iteration:
            secondary.slider_train_iteration = nearest


def main(argv=None):
    args = parse_args(argv)
    gui_mode = 0 if args.ply_path is not None else 1

    logging.basicConfig(stream=sys.stdout, level=logging.INFO)
    log = logging.getLogger()

    if args.debug:
        exception_flags = ox.ExceptionFlags.DEBUG | ox.ExceptionFlags.TRACE_DEPTH | ox.ExceptionFlags.STACK_OVERFLOW
        debug_level = ox.CompileDebugLevel.FULL
        opt_level = ox.CompileOptimizationLevel.LEVEL_0
    else:
        exception_flags = ox.ExceptionFlags.NONE
        debug_level = ox.CompileDebugLevel.MINIMAL
        opt_level = ox.CompileOptimizationLevel.LEVEL_3

    optix_info = {
        "exception_flags": exception_flags,
        "debug_level": debug_level,
        "opt_level": opt_level,
    }

    logging.info("GUI mode: %s (%s)", gui_mode, "PLY" if gui_mode == 0 else "OUTPUT")
    if gui_mode:
        if args.live:
            _wait_for_first_checkpoint(args, logging.getLogger(__name__))

        pointcloud, data_init = load_from_output(
            args.output,
            preload_images=True,
            logger=logging.getLogger(__name__),
        )
        available_iterations = data_init["available_iterations"]
        path_available_iterations = data_init["path_available_iterations"]

        if args.iter is None:
            if not available_iterations:
                raise RuntimeError(f"No checkpoint found in {path_available_iterations}")
            args.iter = available_iterations[-1]

        if args.iter not in available_iterations:
            nearest = min(available_iterations, key=lambda x: abs(x - args.iter))
            logging.warning("Requested iter %s not found; using nearest %s.", args.iter, nearest)
            args.iter = nearest

        pointcloud.restore_model(iteration=args.iter, checkpoint_folder=path_available_iterations)
    else:
        pointcloud, data_init = load_from_ply(args.ply_path)

    state = GeometryState()
    state.point_max_count = max(100, args.support_max_count)
    state.point_radius_scale = max(0.005, min(3.0, args.support_radius_scale))
    state.point_color_by_radius = args.support_color_by_radius
    state.init_state(
        args.max_prim_slice,
        args.width,
        args.height,
        args.iter,
        pointcloud,
        data_init,
        log,
        optix_info,
        gui_mode,
        render_mode=args.render_mode,
        surface_shading=args.surface_shading,
        live_mode=args.live,
        live_refresh=args.live_refresh,
    )

    comparison_root = args.output.parent if args.output is not None else Path("output").resolve()
    state.comparison_primary_label = args.output.name if args.output is not None else args.ply_path.name
    state.comparison_candidates = _discover_output_folders(comparison_root, exclude=args.output)
    if args.compare_output is not None:
        if args.compare_output.parent != comparison_root:
            raise ValueError("--compare_output must currently be a sibling of the primary output folder")
        if args.compare_output.name not in state.comparison_candidates:
            state.comparison_candidates.append(args.compare_output.name)
        state.comparison_selected_index = state.comparison_candidates.index(args.compare_output.name)
        state.comparison_load_requested = args.compare_output.name

    buffer_format = BufferImageFormat.UCHAR4
    output_buffer_type = CudaOutputBufferType.enable_gl_interop()

    window, impl = init_ui("optixRadianceField", state.params.width, state.params.height)
    glfw.set_mouse_button_callback(window, mouse_button_callback)
    glfw.set_cursor_pos_callback(window, cursor_position_callback)
    glfw.set_window_size_callback(window, window_size_callback)
    glfw.set_window_iconify_callback(window, window_iconify_callback)
    glfw.set_key_callback(window, key_callback)
    glfw.set_scroll_callback(window, scroll_callback)
    glfw.set_window_user_pointer(window, state)

    output_buffer = CudaOutputBuffer(output_buffer_type, buffer_format, state.params.width, state.params.height)
    gl_display = GLDisplay(buffer_format)
    comparison_state = None
    comparison_output_buffer = None
    comparison_gl_display = None

    state_update_time = 0.0
    render_time = 0.0
    display_time = 0.0

    tstart = glfw.get_time()
    state.fp_controls.dt = tstart

    while not glfw.window_should_close(window):
        t0 = glfw.get_time()
        glfw.poll_events()
        impl.process_inputs()

        if state.comparison_refresh_requested:
            state.comparison_candidates = _discover_output_folders(comparison_root, exclude=args.output)
            state.comparison_selected_index = min(
                state.comparison_selected_index,
                max(0, len(state.comparison_candidates) - 1),
            )
            state.comparison_refresh_requested = False

        if state.comparison_disable_requested:
            if comparison_output_buffer is not None:
                comparison_output_buffer.cuda_gfx_ressource = None
                comparison_output_buffer.delete_pbo()
            comparison_state = None
            comparison_output_buffer = None
            comparison_gl_display = None
            state.comparison_enabled = False
            state.comparison_label = ""
            state.comparison_error = ""
            state.comparison_disable_requested = False
            window_width, window_height = glfw.get_window_size(window)
            _set_render_size(state, window_width, window_height)
            cp.get_default_memory_pool().free_all_blocks()

        if state.comparison_load_requested is not None:
            requested_name = state.comparison_load_requested
            state.comparison_load_requested = None
            try:
                if comparison_output_buffer is not None:
                    comparison_output_buffer.cuda_gfx_ressource = None
                    comparison_output_buffer.delete_pbo()
                comparison_state = None
                comparison_output_buffer = None
                comparison_gl_display = None
                cp.get_default_memory_pool().free_all_blocks()

                window_width, window_height = glfw.get_window_size(window)
                half_width = max(1, window_width // 2)
                _set_render_size(state, half_width, window_height)
                comparison_state = _build_comparison_state(
                    comparison_root / requested_name,
                    state.current_iteration,
                    args,
                    log,
                    optix_info,
                    half_width,
                    window_height,
                )
                comparison_output_buffer = CudaOutputBuffer(
                    output_buffer_type,
                    buffer_format,
                    half_width,
                    window_height,
                )
                comparison_gl_display = GLDisplay(buffer_format)
                state.comparison_enabled = True
                state.comparison_label = requested_name
                state.comparison_error = ""
            except Exception as exc:
                logging.exception("Could not load comparison model %s", requested_name)
                comparison_state = None
                comparison_output_buffer = None
                comparison_gl_display = None
                state.comparison_enabled = False
                state.comparison_label = ""
                state.comparison_error = str(exc)
                window_width, window_height = glfw.get_window_size(window)
                _set_render_size(state, window_width, window_height)

        state.time = glfw.get_time() - tstart
        window_width, window_height = glfw.get_window_size(window)
        if comparison_state is not None:
            render_width = max(1, window_width // 2)
            _set_render_size(state, render_width, window_height)
            _set_render_size(comparison_state, render_width, window_height)
        else:
            _set_render_size(state, window_width, window_height)
        update_state(output_buffer, state)
        if comparison_state is not None:
            comparison_state.time = state.time
            _sync_comparison_state(state, comparison_state)
            update_state(comparison_output_buffer, comparison_state)
        t1 = glfw.get_time()
        state_update_time += t1 - t0
        t0 = t1

        launch_subframe(output_buffer, state)
        if comparison_state is not None:
            launch_subframe(comparison_output_buffer, comparison_state)
        t1 = glfw.get_time()
        render_time += t1 - t0
        t0 = t1

        if comparison_state is None:
            display_subframe(output_buffer, gl_display, window)
        else:
            framebuffer_width, framebuffer_height = glfw.get_framebuffer_size(window)
            left_width = framebuffer_width // 2
            right_width = framebuffer_width - left_width
            gl_display.display(
                output_buffer.width,
                output_buffer.height,
                left_width,
                framebuffer_height,
                output_buffer.get_pbo(),
                viewport_x=0,
                clear=True,
            )
            comparison_gl_display.display(
                comparison_output_buffer.width,
                comparison_output_buffer.height,
                right_width,
                framebuffer_height,
                comparison_output_buffer.get_pbo(),
                viewport_x=left_width,
                clear=False,
            )
        t1 = glfw.get_time()
        display_time += t1 - t0

        if display_stats(state, state_update_time, render_time, display_time):
            state_update_time = 0.0
            render_time = 0.0
            display_time = 0.0

        imgui.render()
        impl.render(imgui.get_draw_data())
        glfw.swap_buffers(window)
        state.params.subframe_index = state.params.subframe_index + 1
        if comparison_state is not None:
            comparison_state.params.subframe_index = comparison_state.params.subframe_index + 1

    if comparison_output_buffer is not None:
        comparison_output_buffer.cuda_gfx_ressource = None
        comparison_output_buffer.delete_pbo()
    impl.shutdown()
    glfw.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
