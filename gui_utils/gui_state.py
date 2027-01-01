import collections
from types import SimpleNamespace

import cupy as cp
import numpy as np
import optix as ox

from gui_utils.trackball import Trackball
from gui_utils.fps_controls import FPCameraControls
from optix_raycasting import optix_utils as u_ox


class Params:
    _params = collections.OrderedDict([
        ('max_prim_slice', 'u4'),
        ('num_prim', 'u4'),
        ('degree_sh', 'u4'),
        ('max_sh_degree', 'u4'),
        ('num_sg', 'u4'),
        ('max_sg_display', 'u4'),
        ('surface_shading', 'u4'),
        ('bbox_min', '3f4'),
        ('bbox_max', '3f4'),

        ('factor_a', 'u8'),
        ('factor_b', 'u8'),
        ('global_scale', 'f4'),
        ('implicit_slice_offset', 'f4'),
        ('implicit_slice_color_scale', 'f4'),
        ('implicit_slice_overlay', 'u4'),
        ('support_point_scale', 'f4'),
        ('support_point_color_mode', 'u4'),
        ('point_overlay_enabled', 'u4'),
        ('point_source', 'u4'),
        ('point_count', 'u4'),
        ('point_radius_scale', 'f4'),
        ('point_positions', 'u8'),
        ('point_radii', 'u8'),
        ('point_colors', 'u8'),
        ('point_trav_handle', 'u8'),

        # In HRBF GUI this pointer is updated to point to evaluated RGB for the current view.
        ('color_features', 'u8'),
        ('sph_gauss_features', 'u8'),
        ('bandwidth_sharpness', 'u8'),
        ('lobe_axis', 'u8'),
        ('positions', 'u8'),
        ('radii', 'u8'),
        ('normals', 'u8'),

        ('hit_sphere_idx', 'u8'),
        ('hit_overflow', 'u8'),
        ('frame_buffer', 'u8'),
        ('depth_buffer_ptr', 'u8'),
        ('transmittance_buffer', 'u8'),
        ('width', 'u4'),
        ('height', 'u4'),
        ('eye', '3f4'),
        ('u', '3f4'),
        ('v', '3f4'),
        ('w', '3f4'),
        ('trav_handle', 'u8'),
        ('subframe_index', 'i4'),
    ])

    def __init__(self):
        self.handle = ox.LaunchParamsRecord(
            names=tuple(self._params.keys()),
            formats=tuple(self._params.values()),
        )

    def __getattribute__(self, name):
        if name in Params._params.keys():
            item = self.__dict__['handle'][name]
            if isinstance(item, np.ndarray) and item.shape in ((0,), (1,)):
                return item.item()
            if isinstance(item, np.ndarray) and item.shape == (1, 3):
                return item[0]
            return item
        return super().__getattribute__(name)

    def __setattr__(self, name, value):
        if name in Params._params.keys():
            self.handle[name] = value
        elif name in {'handle'}:
            super().__setattr__(name, value)
        else:
            raise AttributeError(name)

    def __str__(self):
        return '\n'.join(f'{k}:  {self.handle[k]}' for k in self._params)


class GeometryState:
    __slots__ = [
        'params', 'time', 'ctx', 'module', 'pipeline', 'pipeline_opts',
        'program_grps', 'sbt', 'gas',
        'camera_mode', 'trackball', 'fp_controls',
        'camera_changed', 'mouse_button', 'resize_dirty', 'minimized', 'is_window_focused',
        'barycenter',
        'path_available_iterations', 'available_iterations', 'current_iteration',
        'slider_train_iteration', 'min_iteration', 'max_iteration',
        'idx_train_im', 'idx_test_im', 'update_train_im', 'update_test_im',
        'min_idx_test_im', 'max_idx_test_im', 'min_idx_train_im', 'max_idx_train_im',
        'gt_image', 'depth_buffer',
        'transmittance_buffer',
        'slider_used', 'print_error_image', 'print_gt_image',
        'log_scale_error',
        'show_added_gaussians', 'update_added_gaussians', 'added_before_iter',
        'train_cam_infos', 'test_cam_infos',
        'train_images', 'test_images',
        'pointcloud', 'which_item', 'gui_mode',
        'pre_ctx', 'cp_rgb', 'hit_sphere_idx', 'hit_overflow', 'hit_overflow_rays', 'log', 'optix_info',
        'render_mode', 'surface_shading', 'depth_display_mode',
        'implicit_slice_offset', 'implicit_slice_extent',
        'implicit_slice_color_scale', 'implicit_slice_overlay',
        'support_point_scale', 'support_point_color_mode',
        'point_overlay_enabled', 'point_source', 'point_radius_scale',
        'point_max_count', 'point_color_by_radius',
        'highlight_grown_points', 'grown_point_display_mode',
        'point_datasets', 'point_gas', 'sbt_points',
        'module_points', 'program_grps_points', 'pipeline_points',
        'live_mode', 'live_refresh', 'last_live_poll_time',
        'live_metrics_path', 'live_metrics', 'last_metrics_mtime',
        'comparison_candidates', 'comparison_selected_index',
        'comparison_load_requested', 'comparison_disable_requested',
        'comparison_refresh_requested', 'comparison_enabled',
        'comparison_primary_label', 'comparison_label', 'comparison_error',
        'neural_background_model', 'cp_neural_background_rgb',
        'module_volume',
        'program_grps_volume',
        'pipeline_volume',
        'sbt_volume',

        'module_first_hit',
        'program_grps_first_hit',
        'pipeline_first_hit',
        'sbt_first_hit',
    ]

    def __init__(self):
        for slot in self.__slots__:
            setattr(self, slot, None)
        self.params = Params()

        self.camera_mode = 0
        self.trackball = Trackball()
        self.fp_controls = FPCameraControls()
        self.fp_controls.camera = self.trackball.camera

        self.camera_changed = True
        self.mouse_button = -1
        self.resize_dirty = False
        self.minimized = False
        self.is_window_focused = False

        self.current_iteration = -1
        self.slider_train_iteration = 0
        self.min_iteration = 0
        self.max_iteration = 0

        self.idx_train_im = 0
        self.idx_test_im = 0
        self.update_train_im = False
        self.update_test_im = False
        self.min_idx_test_im = 0
        self.max_idx_test_im = 0
        self.min_idx_train_im = 0
        self.max_idx_train_im = 0

        self.slider_used = False
        self.print_error_image = False
        self.print_gt_image = False
        self.log_scale_error = False

        self.show_added_gaussians = False
        self.update_added_gaussians = False
        self.added_before_iter = 0

        self.train_cam_infos = []
        self.test_cam_infos = []
        self.train_images = []
        self.test_images = []
        self.pointcloud = None
        self.which_item = -1
        self.pre_ctx = SimpleNamespace()
        self.cp_rgb = None
        self.hit_overflow_rays = 0
        self.neural_background_model = None
        self.cp_neural_background_rgb = None
        self.surface_shading = 0
        self.depth_display_mode = 1
        self.implicit_slice_offset = 0.0
        self.implicit_slice_extent = 1.0
        self.implicit_slice_color_scale = 1.0
        self.implicit_slice_overlay = False
        self.support_point_scale = 0.2
        self.support_point_color_mode = 0
        self.point_overlay_enabled = False
        self.point_source = 0
        self.point_radius_scale = 1.0
        self.point_max_count = 10000
        self.point_color_by_radius = False
        self.highlight_grown_points = False
        self.grown_point_display_mode = "all"
        self.point_datasets = {}
        self.point_gas = None
        self.live_mode = False
        self.live_refresh = 2.0
        self.last_live_poll_time = 0.0
        self.live_metrics_path = None
        self.live_metrics = {}
        self.last_metrics_mtime = 0.0
        self.comparison_candidates = []
        self.comparison_selected_index = 0
        self.comparison_load_requested = None
        self.comparison_disable_requested = False
        self.comparison_refresh_requested = False
        self.comparison_enabled = False
        self.comparison_primary_label = ""
        self.comparison_label = ""
        self.comparison_error = ""

    @property
    def camera(self):
        return self.trackball.camera if self.camera_mode == 0 else self.fp_controls.camera

    @property
    def launch_dimensions(self):
        return (int(self.params.width), int(self.params.height))

    def set_render_mode(self, mode):
        if mode not in {"volume", "first_hit", "depth", "implicit_slice", "support_points"}:
            raise ValueError(f"Unknown render mode: {mode}")

        self.render_mode = mode
        self.params.surface_shading = np.uint32(
            2 if mode == "implicit_slice" else 3 if mode == "support_points" else self.surface_shading
        )
        self.params.subframe_index = 0

        if mode in {"first_hit", "depth"}:
            self.module = self.module_first_hit
            self.program_grps = self.program_grps_first_hit
            self.pipeline = self.pipeline_first_hit
            self.sbt = self.sbt_first_hit
        elif mode == "support_points":
            self.module = self.module_points
            self.program_grps = self.program_grps_points
            self.pipeline = self.pipeline_points
            self.sbt = self.sbt_points
        else:
            self.module = self.module_volume
            self.program_grps = self.program_grps_volume
            self.pipeline = self.pipeline_volume
            self.sbt = self.sbt_volume

        if mode == "support_points":
            from gui_utils.state_handlers import refresh_model_point_dataset, set_point_render_source
            refresh_model_point_dataset(self)
            set_point_render_source(self, self.point_source)

    def set_surface_shading(self, shading):
        if isinstance(shading, str):
            shading = {"color": 0, "neutral": 1, "normals": 4}[shading]
        self.surface_shading = int(shading)
        self.params.surface_shading = np.uint32(
            2 if self.render_mode == "implicit_slice" else
            3 if self.render_mode == "support_points" else
            self.surface_shading
        )
        self.params.subframe_index = 0

    def set_depth_display_mode(self, mode):
        if mode not in {"linear", "inverse"}:
            raise ValueError(f"Unknown depth display mode: {mode}")
        self.depth_display_mode = 1 if mode == "inverse" else 0
        self.params.subframe_index = 0

    def set_implicit_slice_offset(self, offset):
        extent = max(float(self.implicit_slice_extent), 1e-3)
        self.implicit_slice_offset = float(np.clip(offset, -extent, extent))
        self.params.implicit_slice_offset = np.float32(self.implicit_slice_offset)
        self.params.subframe_index = 0

    def set_implicit_slice_overlay(self, enabled):
        self.implicit_slice_overlay = bool(enabled)
        self.params.implicit_slice_overlay = np.uint32(1 if self.implicit_slice_overlay else 0)
        self.params.subframe_index = 0

    def set_implicit_slice_color_scale(self, scale):
        self.implicit_slice_color_scale = float(max(scale, 1e-4))
        self.params.implicit_slice_color_scale = np.float32(self.implicit_slice_color_scale)
        self.params.subframe_index = 0

    def set_support_point_scale(self, scale):
        self.support_point_scale = float(max(scale, 1e-3))
        self.params.support_point_scale = np.float32(self.support_point_scale)
        self.params.subframe_index = 0

    def set_support_point_color_mode(self, mode):
        self.support_point_color_mode = int(mode)
        self.params.support_point_color_mode = np.uint32(self.support_point_color_mode)
        self.params.subframe_index = 0

    def set_point_overlay_enabled(self, enabled):
        self.point_overlay_enabled = bool(enabled)
        self.params.point_overlay_enabled = np.uint32(1 if self.point_overlay_enabled else 0)
        self.params.subframe_index = 0

    def set_point_radius_scale(self, scale):
        self.point_radius_scale = float(max(scale, 1e-3))
        self.params.point_radius_scale = np.float32(self.point_radius_scale)
        self.params.subframe_index = 0

    def set_point_max_count(self, count):
        self.point_max_count = max(100, int(count))
        from gui_utils.state_handlers import refresh_model_point_dataset, set_point_render_source
        refresh_model_point_dataset(self)
        set_point_render_source(self, self.point_source)
        self.params.subframe_index = 0

    def set_point_color_by_radius(self, enabled):
        self.point_color_by_radius = bool(enabled)
        from gui_utils.state_handlers import refresh_model_point_dataset, set_point_render_source
        refresh_model_point_dataset(self)
        set_point_render_source(self, self.point_source)
        self.params.subframe_index = 0

    def set_point_source(self, source):
        from gui_utils.state_handlers import set_point_render_source

        set_point_render_source(self, int(source))
        self.params.subframe_index = 0

    def set_highlight_grown_points(self, enabled):
        from gui_utils.state_handlers import refresh_model_point_dataset, set_point_render_source

        self.highlight_grown_points = bool(enabled)
        refresh_model_point_dataset(self)
        set_point_render_source(self, self.point_source)
        self.params.subframe_index = 0

    def set_grown_point_display_mode(self, mode):
        from gui_utils.state_handlers import refresh_model_point_dataset, set_point_render_source

        if mode not in {"all", "grown_only", "base_only", "all_highlight"}:
            raise ValueError(f"Unknown grown point display mode: {mode}")
        self.grown_point_display_mode = mode
        # Keep the older flag coherent for callers that still use it.
        self.highlight_grown_points = mode == "all_highlight"
        refresh_model_point_dataset(self)
        set_point_render_source(self, self.point_source)
        self.params.subframe_index = 0

    def init_state(self, max_prim_slice, width, height, iteration, pointcloud, data_init,
                log, optix_info, gui_mode, render_mode="volume", surface_shading="color",
                live_mode=False, live_refresh=2.0):
        """Initialize the HRBF GUI state from a loaded pointcloud and loader metadata."""
        from gui_utils.state_handlers import (
            _load_hrbf_to_gpu,
            _load_chamfer_point_datasets,
            commit_hrbf_gpu_data,
            init_launch_params,
            init_camera_state,
        )

        self.log = log
        self.optix_info = optix_info
        self.pointcloud = pointcloud
        self.gui_mode = gui_mode
        self.render_mode = render_mode
        self.set_surface_shading(surface_shading)
        self.live_mode = bool(live_mode)
        self.live_refresh = float(live_refresh)
        self.last_live_poll_time = 0.0
        self.live_metrics_path = data_init.get('live_metrics_path', None)
        self.live_metrics = {}
        self.last_metrics_mtime = 0.0
        self.time = 0.0

        self.params.max_prim_slice = np.uint32(max_prim_slice)
        self.params.width = np.uint32(width)
        self.params.height = np.uint32(height)

        self.hit_sphere_idx = cp.zeros((max_prim_slice * width * height,), dtype=cp.uint32)
        self.hit_overflow = cp.zeros((width * height,), dtype=cp.uint32)
        self.depth_buffer = cp.zeros((width * height,), dtype=cp.float32)
        self.transmittance_buffer = cp.zeros((width * height,), dtype=cp.float32)
        self.params.hit_sphere_idx = self.hit_sphere_idx.data.ptr
        self.params.hit_overflow = self.hit_overflow.data.ptr
        self.params.depth_buffer_ptr = self.depth_buffer.data.ptr
        self.params.transmittance_buffer = 0

        background_payload = getattr(pointcloud, "background_payload", None)
        if background_payload:
            import torch
            from utils.neural_background import load_background_from_payload
            self.neural_background_model = load_background_from_payload(background_payload, torch.device("cuda"))
            if self.neural_background_model is not None:
                self.neural_background_model.eval()
                self.params.transmittance_buffer = self.transmittance_buffer.data.ptr

        self.available_iterations = data_init.get('available_iterations', [])
        self.path_available_iterations = data_init.get('path_available_iterations', None)
        self.current_iteration = iteration if iteration is not None else -1
        self.slider_train_iteration = self.current_iteration if self.current_iteration is not None else 0

        if self.available_iterations:
            self.min_iteration = min(self.available_iterations)
            self.max_iteration = max(self.available_iterations)
            self.added_before_iter = self.max_iteration

        self.train_cam_infos = data_init.get('train_cam_infos', [])
        self.test_cam_infos = data_init.get('test_cam_infos', [])
        self.train_images = data_init.get('train_images', [])
        self.test_images = data_init.get('test_images', [])
        self.min_idx_train_im = 0
        self.max_idx_train_im = max(0, len(self.train_cam_infos) - 1)
        self.min_idx_test_im = 0
        self.max_idx_test_im = max(0, len(self.test_cam_infos) - 1)

        gpu = _load_hrbf_to_gpu(pointcloud)
        _load_chamfer_point_datasets(self, data_init, gpu["bb_min"].get(), gpu["bb_max"].get())
        np_positions = cp.asnumpy(gpu['positions'])
        self.barycenter = np_positions.mean(axis=0) if np_positions.size else np.zeros(3, dtype=np.float32)

        if gui_mode and len(self.train_cam_infos) > 0:
            cam = self.train_cam_infos[0]
            T, R = cam.T, cam.R
            eye = -R @ T
            len_look_at = np.dot(self.barycenter - eye, R[:, 2])
            look_at = eye + R[:, 2] * len_look_at
            up = -R[:, 1]
            fov_y = cam.FoVy * 180 / np.pi
            init_camera_state(self, eye=eye, look_at=look_at, up=up, fov_y=fov_y)
        else:
            init_camera_state(self, look_at=self.barycenter)

        self.ctx = u_ox.create_context(log)
        self.pipeline_opts = ox.PipelineCompileOptions(
            traversable_graph_flags=ox.TraversableGraphFlags.ALLOW_SINGLE_GAS,
            num_payload_values=2,
            num_attribute_values=0,
            exception_flags=optix_info.get('exception_flags', ox.ExceptionFlags.NONE),
            pipeline_launch_params_variable_name='params',
        )

        debug_level = optix_info.get('debug_level', ox.CompileDebugLevel.DEFAULT)

        # Volume HRBF pipeline
        self.module_volume = u_ox.create_module(self.ctx, self.pipeline_opts, stage='gui', radiance_mode=pointcloud.radiance_mode)
        self.program_grps_volume = u_ox.create_program_groups(self.ctx, self.module_volume)
        self.pipeline_volume = u_ox.create_pipeline(
            self.ctx,
            program_grps=self.program_grps_volume,
            pipeline_options=self.pipeline_opts,
            debug_level=debug_level,
        )

        # First-hit implicit surface pipeline
        self.module_first_hit = u_ox.create_module(self.ctx, self.pipeline_opts, stage='gui_first_hit', radiance_mode=pointcloud.radiance_mode)
        self.program_grps_first_hit = u_ox.create_program_groups(self.ctx, self.module_first_hit)
        self.pipeline_first_hit = u_ox.create_pipeline(
            self.ctx,
            program_grps=self.program_grps_first_hit,
            pipeline_options=self.pipeline_opts,
            debug_level=debug_level,
        )

        # Point overlay pipeline
        self.module_points = u_ox.create_module(self.ctx, self.pipeline_opts, stage='gui_points')
        self.program_grps_points = u_ox.create_program_groups(self.ctx, self.module_points)
        self.pipeline_points = u_ox.create_pipeline(
            self.ctx,
            program_grps=self.program_grps_points,
            pipeline_options=self.pipeline_opts,
            debug_level=debug_level,
        )

        init_launch_params(self)

        # Creates GAS, SBTs and fills params.
        commit_hrbf_gpu_data(self, gpu)

        self.set_render_mode(render_mode)
