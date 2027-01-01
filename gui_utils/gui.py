import glfw
import OpenGL.GL as gl

import imgui
from imgui.integrations.glfw import GlfwRenderer
from .vecmath import normalize
import numpy as np
import cupy as cp
from .state_handlers import update_rgb_for_current_view


def static_vars(**kwargs):
    def decorate(f):
        for k in kwargs:
            setattr(f, k, kwargs[k])
        return f
    return decorate


def init_gl():
    gl.glClearColor(0.212, 0.271, 0.31, 1.0)
    gl.glClear(gl.GL_COLOR_BUFFER_BIT)


def init_imgui(window):
    imgui.create_context()
    impl = GlfwRenderer(window)
    impl.io.fonts.add_font_default()
    imgui.core.style_colors_dark()
    imgui.get_style().window_border_size = 0.0
    return impl


def init_ui(window_title, width, height):
    if not glfw.init():
        raise RuntimeError("Could not initialize OpenGL context")

    window = glfw.create_window(int(width), int(height), window_title, None, None)
    glfw.make_context_current(window)
    if not window:
        raise RuntimeError("Could not initialize Window")

    glfw.swap_interval(0)
    init_gl()
    impl = init_imgui(window)
    return window, impl


def display_text(text, x, y):
    imgui.set_next_window_bg_alpha(0.0)
    imgui.set_next_window_position(x, y)

    flags = (imgui.WINDOW_NO_TITLE_BAR | imgui.WINDOW_NO_RESIZE | imgui.WINDOW_NO_MOVE |
             imgui.WINDOW_NO_SCROLLBAR | imgui.WINDOW_NO_SAVED_SETTINGS | imgui.WINDOW_NO_INPUTS)

    imgui.begin("TextOverlayFG", None, flags)
    imgui.push_style_color(imgui.COLOR_TEXT, 0.7, 0.7, 0.7, 1.0)
    imgui.text(text)
    imgui.pop_style_color()
    imgui.end()


@static_vars(total_subframe_count=0, last_update_frames=0, last_update_time=None, display_text="")
def display_stats(state, state_update_time, render_time, display_time):
    panel_width = 390
    display_update_min_interval_time = 0.5
    cur_time = glfw.get_time()

    display_stats.last_update_frames += 1
    last_update_time = display_stats.last_update_time or cur_time - 0.5
    last_update_frames = display_stats.last_update_frames
    total_subframe_count = display_stats.total_subframe_count
    dt = cur_time - last_update_time

    do_update = (dt > display_update_min_interval_time) or (total_subframe_count == 0)
    if do_update:
        fps = last_update_frames / dt
        state_ms = 1000.0 * state_update_time / last_update_frames
        render_ms = 1000.0 * render_time / last_update_frames
        display_ms = 1000.0 * display_time / last_update_frames

        display_stats.last_update_time = cur_time
        display_stats.last_update_frames = 0
        display_stats.display_text = f"""{fps:5.1f} fps

state update: {state_ms:8.1f} ms
render      : {render_ms:8.1f} ms
display     : {display_ms:8.1f} ms
"""
        if getattr(state, "hit_overflow", None) is not None:
            state.hit_overflow_rays = int(cp.count_nonzero(state.hit_overflow).get())

    imgui.new_frame()
    display_text(display_stats.display_text, 10.0, 10.0)

    flag = imgui.WINDOW_ALWAYS_AUTO_RESIZE
    imgui.begin("Menu", False, flag)
    state.is_window_focused = imgui.is_window_focused()

    if state.gui_mode:
        expanded, _ = imgui.collapsing_header("Model comparison", True)
        if expanded:
            imgui.begin_child("Model comparison controls", panel_width, 145, border=True)
            if imgui.radio_button("Single model", not state.comparison_enabled):
                state.comparison_disable_requested = True
            imgui.same_line()
            imgui.text("Side by side" if state.comparison_enabled else "Select a second model")

            candidates = list(getattr(state, "comparison_candidates", []))
            if candidates:
                state.comparison_selected_index = min(
                    int(state.comparison_selected_index), len(candidates) - 1
                )
                changed_model, selected_index = imgui.combo(
                    "Second output",
                    state.comparison_selected_index,
                    candidates,
                )
                if changed_model:
                    state.comparison_selected_index = selected_index
                if imgui.button("Load side by side"):
                    state.comparison_load_requested = candidates[state.comparison_selected_index]
                imgui.same_line()
                if imgui.button("Refresh folders"):
                    state.comparison_refresh_requested = True
            else:
                imgui.text("No compatible output folder found")
                if imgui.button("Refresh folders"):
                    state.comparison_refresh_requested = True

            if state.comparison_enabled:
                imgui.text(f"Left: {state.comparison_primary_label}")
                imgui.text(f"Right: {state.comparison_label}")
            else:
                imgui.text(f"Displayed: {state.comparison_primary_label}")
            if state.comparison_error:
                imgui.text(f"Error: {state.comparison_error}")
            state.is_window_focused = imgui.is_window_focused() or state.is_window_focused
            imgui.end_child()

    if state.gui_mode:
        expanded = True
        expanded, _ = imgui.collapsing_header("Training checkpoint", expanded)
        if expanded:
            imgui.begin_child("Choose iteration", panel_width, 95, border=True)
            changed_live, state.live_mode = imgui.checkbox("Live latest checkpoint", state.live_mode)
            if changed_live:
                state.last_live_poll_time = 0.0

            imgui.text(f"Current iteration: {state.current_iteration}")
            imgui.text("Choose iteration")
            changed, state.slider_train_iteration = imgui.slider_int(
                "", state.slider_train_iteration, state.min_iteration, state.max_iteration
            )
            if imgui.is_item_active():
                state.which_item = 0
            state.is_window_focused = imgui.is_window_focused() or state.is_window_focused
            imgui.end_child()

    if state.gui_mode:
        expanded = True
        expanded, _ = imgui.collapsing_header("Training progress", expanded)
        if expanded:
            imgui.begin_child("Training progress values", panel_width, 150, border=True)
            metrics = getattr(state, "live_metrics", {}) or {}
            if metrics:
                imgui.text(f"Metrics iter: {metrics.get('iteration', '-')}")
                imgui.text(f"Viewed iter: {state.current_iteration}")
                imgui.separator()
                imgui.text(f"PSNR current: {metrics.get('psnr', '-')} dB")
                imgui.text(f"Loss: {metrics.get('loss', '-')}")
                imgui.text(f"L1: {metrics.get('l1', '-')}")
                imgui.text(f"Reg: {metrics.get('reg', '-')}")
                if "entropy" in metrics:
                    imgui.text(f"Entropy: {metrics.get('entropy', '-')}")
                imgui.separator()
                imgui.text(f"Points: {metrics.get('num_points', '-')}")
                imgui.text(f"Global scale: {metrics.get('global_scale', '-')}")
            else:
                imgui.text("Waiting for live metrics...")
                imgui.text(f"Viewed iter: {state.current_iteration}")
            state.is_window_focused = imgui.is_window_focused() or state.is_window_focused
            imgui.end_child()

    if state.gui_mode:
        expanded = True
        expanded, _ = imgui.collapsing_header("Comparison with Train/Test set", expanded)
        if expanded:
            imgui.begin_child("Test-train set Image", panel_width, 180, border=True)
            imgui.text("Test set Image")
            state.update_test_im, state.idx_test_im = imgui.slider_int(
                "Test index", state.idx_test_im, state.min_idx_test_im, state.max_idx_test_im
            )
            if imgui.is_item_active():
                state.which_item = 1

            imgui.dummy(0.0, 10.0)
            imgui.text("Train set Image")
            state.update_train_im, state.idx_train_im = imgui.slider_int(
                "Train index", state.idx_train_im, state.min_idx_train_im, state.max_idx_train_im
            )
            if imgui.is_item_active():
                state.which_item = 2
            imgui.dummy(0.0, 10.0)

            imgui.push_style_color(imgui.COLOR_BUTTON, 0.2599 * (0.5 if state.print_error_image else 1.0),
                                   0.58999 * (0.5 if state.print_error_image else 1.0),
                                   0.98 * (0.5 if state.print_error_image else 1.0), 0.4)
            if imgui.button("Error Image") and state.slider_used:
                state.print_error_image = not state.print_error_image
                if state.print_error_image:
                    state.print_gt_image = False
            if imgui.is_item_active():
                state.which_item = 3
            imgui.pop_style_color()

            imgui.same_line()
            changed, state.log_scale_error = imgui.checkbox("Log scale", state.log_scale_error)
            if imgui.is_item_active():
                state.which_item = 4

            imgui.dummy(0.0, 5.0)
            imgui.push_style_color(imgui.COLOR_BUTTON, 0.2599 * (0.5 if state.print_gt_image else 1.0),
                                   0.58999 * (0.5 if state.print_gt_image else 1.0),
                                   0.98 * (0.5 if state.print_gt_image else 1.0), 0.4)
            if imgui.button("GT Image") and state.slider_used:
                state.print_gt_image = not state.print_gt_image
                if state.print_gt_image:
                    state.print_error_image = False
            if imgui.is_item_active():
                state.which_item = 5
            imgui.pop_style_color()

            state.is_window_focused = imgui.is_window_focused() or state.is_window_focused
            imgui.end_child()

    sub_menu_render_expanded = True
    sub_menu_render_expanded, _ = imgui.collapsing_header("Render mode", sub_menu_render_expanded)

    if sub_menu_render_expanded:
        imgui.begin_child("Render mode controls", panel_width, 365, border=True)

        if imgui.radio_button("Volume HRBF", state.render_mode == "volume"):
            state.set_render_mode("volume")

        if imgui.radio_button("First-hit surface", state.render_mode == "first_hit"):
            state.set_render_mode("first_hit")

        if imgui.radio_button("Depth", state.render_mode == "depth"):
            state.set_render_mode("depth")

        if imgui.radio_button("Implicit image plane", state.render_mode == "implicit_slice"):
            state.set_render_mode("implicit_slice")

        if imgui.radio_button("Support points", state.render_mode == "support_points"):
            state.set_render_mode("support_points")

        if state.render_mode in {"volume", "first_hit", "depth", "implicit_slice"}:
            imgui.text(
                f"Support-list overflow rays: {int(state.hit_overflow_rays)} "
                f"(limit {int(state.params.max_prim_slice)})"
            )

        if state.render_mode == "depth":
            imgui.text("Depth contrast")
            if imgui.radio_button("Inverse (foreground detail)", state.depth_display_mode == 1):
                state.set_depth_display_mode("inverse")
            if imgui.radio_button("Linear (metric depth)", state.depth_display_mode == 0):
                state.set_depth_display_mode("linear")

        if state.render_mode == "implicit_slice":
            changed_overlay, overlay = imgui.checkbox("Overlay volume", state.implicit_slice_overlay)
            if changed_overlay:
                state.set_implicit_slice_overlay(overlay)
            changed_points, points_overlay = imgui.checkbox("Overlay points", state.point_overlay_enabled)
            if changed_points:
                state.set_point_overlay_enabled(points_overlay)
            changed_offset, state.implicit_slice_offset = imgui.slider_float(
                "Plane offset",
                state.implicit_slice_offset,
                -state.implicit_slice_extent,
                state.implicit_slice_extent,
                "%.4f",
            )
            if changed_offset:
                state.set_implicit_slice_offset(state.implicit_slice_offset)
            if imgui.is_item_active():
                state.which_item = 12
            changed_scale, state.implicit_slice_color_scale = imgui.slider_float(
                "Color scale",
                state.implicit_slice_color_scale,
                0.05,
                20.0,
                "%.3f",
            )
            if changed_scale:
                state.set_implicit_slice_color_scale(state.implicit_slice_color_scale)

        if state.render_mode == "support_points" or state.point_overlay_enabled:
            imgui.separator()
            imgui.text("Point cloud")
            if imgui.radio_button("Model supports", state.point_source == 0):
                state.set_point_source(0)
            if state.point_source == 0:
                imgui.text("Supports to display")
                if imgui.radio_button("All supports", state.grown_point_display_mode == "all"):
                    state.set_grown_point_display_mode("all")
                if imgui.radio_button("Grown only", state.grown_point_display_mode == "grown_only"):
                    state.set_grown_point_display_mode("grown_only")
                if imgui.radio_button("Initial only", state.grown_point_display_mode == "base_only"):
                    state.set_grown_point_display_mode("base_only")
                if imgui.radio_button("All + highlight grown", state.grown_point_display_mode == "all_highlight"):
                    state.set_grown_point_display_mode("all_highlight")
                if (
                    state.grown_point_display_mode == "grown_only"
                    and int(state.params.point_count) == 0
                ):
                    imgui.text("No grown points at this iteration")
            if 1 in getattr(state, "point_datasets", {}):
                if imgui.radio_button("Chamfer reference", state.point_source == 1):
                    state.set_point_source(1)
            if 2 in getattr(state, "point_datasets", {}):
                if imgui.radio_button("Chamfer prediction", state.point_source == 2):
                    state.set_point_source(2)
            if state.point_source in (1, 2):
                imgui.text("Chamfer RGB:")
                imgui.text("white->red = valid error magnitude")
                imgui.text("green = outlier above max_dist")
                imgui.text("blue = outside eval mask/bounds")
            changed_scale, state.point_radius_scale = imgui.slider_float(
                "Radius multiplier",
                state.point_radius_scale,
                0.005,
                3.0,
                "%.4f",
            )
            if changed_scale:
                state.set_point_radius_scale(state.point_radius_scale)
            if imgui.button("Show r"):
                state.set_point_radius_scale(1.0)
            imgui.same_line()
            if imgui.button("Show support 3r"):
                state.set_point_radius_scale(3.0)
            changed_count, state.point_max_count = imgui.slider_int(
                "Displayed supports",
                state.point_max_count,
                100,
                100000,
            )
            if changed_count:
                state.set_point_max_count(state.point_max_count)
            changed_radius_color, radius_color = imgui.checkbox(
                "Color by radius (blue small, red large)",
                state.point_color_by_radius,
            )
            if changed_radius_color:
                state.set_point_color_by_radius(radius_color)

        if state.render_mode == "first_hit":
            imgui.separator()
            imgui.text("First-hit shading")
            if imgui.radio_button("Learned color", state.surface_shading == 0):
                state.set_surface_shading("color")
            if imgui.radio_button("Neutral normals", state.surface_shading == 1):
                state.set_surface_shading("neutral")
            if imgui.radio_button("Implicit gradient normals", state.surface_shading == 4):
                state.set_surface_shading("normals")
            if state.surface_shading == 4:
                imgui.text("RGB = 0.5 * (normalize(grad F) + 1), world space")

        state.is_window_focused = imgui.is_window_focused() or state.is_window_focused
        imgui.end_child()
        
    expanded = True
    expanded, _ = imgui.collapsing_header("Colorimetric properties", expanded)
    if expanded:
        imgui.begin_child("Spherical Harmonics Degree", panel_width, 50, border=True)
        imgui.text("Spherical Harmonics Degree")
        changed_sh, state.pre_ctx.degree_sh = imgui.slider_int(
            "", state.pre_ctx.degree_sh, 0, state.pre_ctx.max_sh_degree
        )
        if imgui.is_item_active():
            state.which_item = 6
        state.is_window_focused = imgui.is_window_focused() or state.is_window_focused
        imgui.end_child()

        imgui.begin_child("Number of Spherical Gaussians", panel_width, 50, border=True)
        imgui.text("Number of Spherical Gaussians")
        changed_sg, state.pre_ctx.num_sg = imgui.slider_int(
            "", state.pre_ctx.num_sg, 0, state.pre_ctx.max_sg_display
        )
        if changed_sg or changed_sh:
            update_rgb_for_current_view(state)
        if imgui.is_item_active():
            state.which_item = 11
        state.is_window_focused = imgui.is_window_focused() or state.is_window_focused
        imgui.end_child()

    expanded = True
    expanded, _ = imgui.collapsing_header("Camera choice", expanded)
    if expanded:
        imgui.begin_child("Camera choice", panel_width, 60, border=True)
        if imgui.radio_button("Trackball", state.camera_mode == 0):
            source_camera = state.fp_controls.camera
            state.trackball.camera.eye = source_camera.eye.copy()
            state.trackball.camera.look_at = source_camera.look_at.copy()
            state.trackball.camera.up = source_camera.up.copy()
            state.trackball.camera.fov_y = source_camera.fov_y
            state.camera_mode = 0
            state.which_item = 9
            direction = state.camera.look_at - state.camera.eye
            direction = direction / np.linalg.norm(direction)
            state.camera.look_at = state.camera.eye + np.dot(state.barycenter - state.camera.eye, direction) * direction
            state.trackball.reinitialize_orientation_from_camera()
            state.fp_controls.keys_pressed.clear()
        imgui.same_line()
        if imgui.radio_button("First person", state.camera_mode == 1):
            source_camera = state.trackball.camera
            state.fp_controls.camera.eye = source_camera.eye.copy()
            state.fp_controls.camera.look_at = source_camera.look_at.copy()
            state.fp_controls.camera.up = source_camera.up.copy()
            state.fp_controls.camera.fov_y = source_camera.fov_y
            state.fp_controls.prev_t = glfw.get_time()
            state.camera_mode = 1
            state.which_item = 9
        if imgui.button("Reset global up direction"):
            _, v, _ = state.camera.uvw_frame()
            state.fp_controls.camera.up = normalize(+v)
        state.is_window_focused = imgui.is_window_focused() or state.is_window_focused
        imgui.end_child()

        if state.camera_mode == 1:
            imgui.begin_child("FPS inspection controls", panel_width, 118, border=True)
            imgui.text("FPS inspection")
            changed_speed, speed = imgui.slider_float(
                "Speed", state.fp_controls.move_speed, 0.01, 20.0, "%.3f"
            )
            if changed_speed:
                state.fp_controls.move_speed = speed
            changed_sensitivity, sensitivity = imgui.slider_float(
                "Mouse", state.fp_controls.mouse_sensitivity, 0.01, 0.5, "%.2f"
            )
            if changed_sensitivity:
                state.fp_controls.mouse_sensitivity = sensitivity
            imgui.text("WASD move | Q/E vertical | LMB look")
            imgui.text("Wheel speed | Shift fast | Ctrl precise | F focus")
            state.is_window_focused = imgui.is_window_focused() or state.is_window_focused
            imgui.end_child()

    imgui.end()
    imgui.render()
    imgui.end_frame()
    display_stats.total_subframe_count += 1
    return do_update
