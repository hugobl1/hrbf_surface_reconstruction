"""Configuration loading, overrides, and publication preflight checks."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Iterable, Mapping

from omegaconf import DictConfig, ListConfig, OmegaConf


class ConfigValidationError(ValueError):
    """Raised when a configuration cannot safely start a run."""


_ALLOWED_KEYS: Mapping[str, set[str]] = {
    "": {"scene", "pointcloud", "training", "save"},
    "scene": {
        "source_path", "images", "data_device", "white_background", "eval",
        "load_allres", "resolution", "train_resolution_radii",
        "test_resolution_radii",
    },
    "pointcloud": {"radiance_mode", "data_type", "init_method", "pth", "rg_ply", "ply"},
    "pointcloud.pth": {"model_folder", "iter"},
    "pointcloud.rg_ply": {"path"},
    "pointcloud.ply": {
        "ply_name", "sh_nb", "sg_nb", "global_scale", "bounding_sphere",
        "initial_radius_scale", "initial_radius_neighbors", "initial_radius_mode", "init_solver",
        "closed_form_eta", "hrbf_init", "n_rnd_pts", "max_points",
    },
    "pointcloud.ply.hrbf_init": {
        "k_neighbors", "regularization", "value_weight", "normal_weight",
        "max_iter", "atol", "btol", "factor_b_nonnegative",
        "max_global_points", "chunk_size",
    },
    "training": {
        "seed", "checkpoint", "restore_checkpoint", "checkpoint_folder",
        "max_prim_slice", "n_iters", "profile_timing", "save_debug_images",
        "check_grad_anomaly", "skip_final_eval", "optix_sync_launches",
        "optix_gas_update", "optix_gas_rebuild_interval",
        "hard_gaussian_support_3r",
        "unlock_color_features", "limit_degree_tot", "limit_degree_sh",
        "unlock_freq", "densify_until_iter", "densify_from_iter",
        "densification_interval", "densify_grad_threshold", "lambda_iso",
        "lambda_reg_weights", "lambda_reg_factor_b", "lambda_reg_factor_a", "hrbf_l2_weights",
        "lambda_entropy_loss", "lambda_support_direction_consistency",
        "support_direction_sample_count", "support_direction_neighbor_window",
        "geometry_regularization", "jitter", "rnd_sample", "supersampling_x",
        "supersampling_y", "normalize_normal", "normalize_lobe_axis",
        "optimization", "use_random_background", "use_neural_background",
        "neural_background_type", "neural_background_lr",
        "neural_background_resolution", "neural_background_n_samples",
        "neural_background_outside_radius", "neural_background_outside_depth",
        "use_prunning", "use_prunning_alpha", "max_scale", "surface_growing",
        "live_viewer_save_interval", "live_viewer_keep_checkpoints", "live_metrics_interval",
        "monitor_iterations", "monitor_num_views",
        "checkpoint_interval", "save_initial_checkpoint",
    },
    "training.geometry_regularization": {
        "enabled", "name", "tangent_weight", "curvature_variation_weight",
        "tangent_offset_scales", "curvature_variation_scales", "fairness_scale",
        "robust_angle_degrees", "max_cached_roots", "roots_per_iteration",
        "auxiliary_roots", "support_neighbors", "start_iteration",
        "warmup_iterations", "root_refresh_interval", "diagnostic_interval",
        "random_seed", "auxiliary_seed", "field_backend", "root_backend",
        "branch_backend",
        "root_views_per_refresh", "root_rays_per_view",
    },
    "training.surface_growing": {
        "enabled", "strategy", "from_iter", "until_iter", "interval",
        "num_cameras", "n_rays", "max_support_points_per_grow",
        "max_reference_points", "max_candidates", "max_new_points",
        "distance_threshold", "max_distance_threshold", "opacity_threshold",
        "ray_selection", "hit_radius_factor", "k_neighbors", "chunk_size",
        "distance_chunk_size", "exact_recheck", "initialization", "zero_constraint_blend",
        "max_radius_growth_factor",
        "anchor_sample_count",
        "anchor_min_photometric_error", "anchor_opacity_weight",
        "anchor_consensus_views",
        "anchor_min_relative_depth_gap", "anchor_root_tolerance",
        "anchor_accept_missing_root",
    },
    "training.optimization": {
        "global_scale", "factor_a", "factor_b", "position", "rgb", "sh",
        "normal", "scale", "sph_gauss_features", "bandwidth_sharpness",
        "lobe_axis",
    },
    "save": {"models", "screenshots", "metrics"},
}

_OPTIMIZER_KEYS = {
    "scheduler", "init_lr", "final_lr", "decay_step", "delay_step",
    "donotuse_steps",
}

_REQUIRED_PATHS = (
    "scene.source_path", "scene.images", "scene.data_device",
    "scene.white_background", "scene.eval", "scene.load_allres",
    "scene.resolution", "scene.train_resolution_radii",
    "scene.test_resolution_radii", "pointcloud.data_type",
    "pointcloud.init_method", "training.checkpoint", "training.max_prim_slice",
    "training.n_iters", "training.optimization", "save.models",
    "save.screenshots", "save.metrics",
)


def load_config(path: str | os.PathLike[str]) -> DictConfig:
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigValidationError(f"Configuration file not found: {config_path}")
    try:
        config = OmegaConf.load(config_path)
    except Exception as exc:
        raise ConfigValidationError(f"Cannot parse {config_path}: {exc}") from exc
    if not isinstance(config, DictConfig):
        raise ConfigValidationError("The configuration root must be a mapping")
    return config


def config_sha256(path: str | os.PathLike[str]) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _parse_override(raw: str):
    try:
        return OmegaConf.create("value: " + raw)["value"]
    except Exception as exc:
        raise ConfigValidationError(f"Invalid override value {raw!r}: {exc}") from exc


def apply_overrides(
    config: DictConfig,
    names: Iterable[str] | None,
    values: Iterable[str] | None,
) -> None:
    if (names is None) != (values is None):
        raise ConfigValidationError("--arg_names and --arg_values must be provided together")
    if names is None:
        return
    names = list(names)
    values = list(values)
    if len(names) != len(values):
        raise ConfigValidationError(
            f"Override count mismatch: {len(names)} names for {len(values)} values"
        )
    sentinel = object()
    for name, raw_value in zip(names, values):
        if not name or name.startswith(".") or name.endswith("."):
            raise ConfigValidationError(f"Invalid override path: {name!r}")
        current = OmegaConf.select(config, name, default=sentinel)
        if current is sentinel:
            raise ConfigValidationError(f"Unknown configuration key: {name}")
        parsed = _parse_override(raw_value)
        if current is not None:
            if isinstance(current, bool) and not isinstance(parsed, bool):
                raise ConfigValidationError(f"{name} expects a boolean")
            if isinstance(current, int) and not isinstance(current, bool):
                if not isinstance(parsed, int) or isinstance(parsed, bool):
                    raise ConfigValidationError(f"{name} expects an integer")
            elif isinstance(current, float):
                if not isinstance(parsed, (int, float)) or isinstance(parsed, bool):
                    raise ConfigValidationError(f"{name} expects a number")
                parsed = float(parsed)
            elif isinstance(current, str) and not isinstance(parsed, str):
                raise ConfigValidationError(f"{name} expects a string")
            elif isinstance(current, ListConfig) and not isinstance(parsed, (list, ListConfig)):
                raise ConfigValidationError(f"{name} expects a YAML list")
        OmegaConf.update(config, name, parsed, merge=False)


def _check_unknown_keys(node: DictConfig, path: str = "") -> None:
    if path.startswith("training.optimization."):
        allowed = _OPTIMIZER_KEYS
    else:
        allowed = _ALLOWED_KEYS.get(path)
    if allowed is None:
        return
    unknown = sorted(set(node.keys()) - allowed)
    if unknown:
        prefix = f"{path}." if path else ""
        raise ConfigValidationError(
            "Unknown configuration key(s): " + ", ".join(prefix + key for key in unknown)
        )
    for key, value in node.items():
        if isinstance(value, DictConfig):
            child_path = f"{path}.{key}" if path else key
            _check_unknown_keys(value, child_path)


def _require(config: DictConfig, path: str):
    value = OmegaConf.select(config, path, default=None)
    if value is None:
        raise ConfigValidationError(f"Missing required configuration value: {path}")
    return value


def _positive(config: DictConfig, path: str, *, allow_zero: bool = False) -> None:
    value = _require(config, path)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigValidationError(f"{path} must be numeric")
    if value < 0 or (value == 0 and not allow_zero):
        relation = "non-negative" if allow_zero else "positive"
        raise ConfigValidationError(f"{path} must be {relation}, got {value}")


def validate_config(config: DictConfig, *, require_source: bool = False) -> None:
    _check_unknown_keys(config)
    for path in _REQUIRED_PATHS:
        _require(config, path)

    for key in ("models", "screenshots", "metrics"):
        relative = Path(str(config.save[key]))
        if relative.is_absolute() or ".." in relative.parts:
            raise ConfigValidationError(f"save.{key} must be relative to the run directory")

    if config.pointcloud.data_type not in {"float32", "float64"}:
        raise ConfigValidationError("pointcloud.data_type must be float32 or float64")
    if config.pointcloud.get("radiance_mode", "coupled") not in ("coupled", "decoupled"):
        raise ConfigValidationError("pointcloud.radiance_mode must be coupled or decoupled")
    init_method = config.pointcloud.init_method
    if init_method not in {"ply", "pth", "rg_ply"}:
        raise ConfigValidationError(f"Unsupported pointcloud.init_method: {init_method!r}")
    if init_method == "ply":
        _require(config, "pointcloud.ply.ply_name")
        radius_neighbors = OmegaConf.select(
            config, "pointcloud.ply.initial_radius_neighbors", default=3
        )
        mode = OmegaConf.select(config, "pointcloud.ply.initial_radius_mode", default="rms")
        if mode not in ("rms", "kth"):
            raise ConfigValidationError("pointcloud.ply.initial_radius_mode must be rms or kth")
        if type(radius_neighbors) is not int or radius_neighbors not in {1, 3, 6, 12, 24}:
            raise ConfigValidationError(
                "pointcloud.ply.initial_radius_neighbors must be one of 1, 3, 6, 12, or 24"
            )
        solver = OmegaConf.select(config, "pointcloud.ply.init_solver", default="random")
        if solver not in {"random", "local_hrbf", "closed_form"}:
            raise ConfigValidationError(f"Unsupported pointcloud.ply.init_solver: {solver!r}")
        if solver == "closed_form":
            _positive(config, "pointcloud.ply.closed_form_eta", allow_zero=True)
            if not math.isfinite(config.pointcloud.ply.closed_form_eta):
                raise ConfigValidationError("pointcloud.ply.closed_form_eta must be finite")
        if solver == "local_hrbf":
            for path in (
                "pointcloud.ply.hrbf_init.k_neighbors",
                "pointcloud.ply.hrbf_init.regularization",
                "pointcloud.ply.hrbf_init.value_weight",
                "pointcloud.ply.hrbf_init.normal_weight",
                "pointcloud.ply.hrbf_init.max_iter",
            ):
                _positive(config, path)
    elif init_method == "pth":
        _require(config, "pointcloud.pth.model_folder")
        _positive(config, "pointcloud.pth.iter", allow_zero=True)
    elif init_method == "rg_ply":
        _require(config, "pointcloud.rg_ply.path")

    _positive(config, "training.n_iters")
    _positive(config, "training.max_prim_slice")
    _positive(config, "training.checkpoint", allow_zero=True)
    restore_checkpoint = bool(OmegaConf.select(config, "training.restore_checkpoint", default=False))
    if config.training.checkpoint > 0 or restore_checkpoint:
        _require(config, "training.checkpoint_folder")
    for path in ("scene.train_resolution_radii", "scene.test_resolution_radii"):
        values = _require(config, path)
        if not values or any(isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 for v in values):
            raise ConfigValidationError(f"{path} must be a non-empty list of positive numbers")

    weights = config.training.get("hrbf_l2_weights")
    if weights is not None:
        if not isinstance(weights, ListConfig) or len(weights) != 2 or any(
            type(w) not in (int, float) or not math.isfinite(w) or w < 0 for w in weights
        ):
            raise ConfigValidationError("training.hrbf_l2_weights expects two finite non-negative weights")
        if any(config.training.get(key) is not None for key in ("lambda_reg_factor_a", "lambda_reg_factor_b")):
            raise ConfigValidationError("Use either hrbf_l2_weights or explicit factor weights")

    geometry = OmegaConf.select(config, "training.geometry_regularization")
    if geometry is not None and bool(OmegaConf.select(geometry, "enabled", default=False)):
        supersampling = (
            config.training.supersampling_x,
            config.training.supersampling_y,
        )
        if supersampling != (1, 1):
            raise ConfigValidationError(
                "geometry regularization requires training supersampling_x=1 "
                "and supersampling_y=1"
            )
        if geometry.name != "tangent_curvature_variation":
            raise ConfigValidationError(f"Unsupported geometry regularizer: {geometry.name!r}")
        if OmegaConf.select(geometry, "branch_backend", default="eager") not in {"eager", "compiled"}:
            raise ConfigValidationError("geometry_regularization.branch_backend must be 'eager' or 'compiled'")
        for key in (
            "fairness_scale",
            "robust_angle_degrees", "max_cached_roots", "roots_per_iteration",
            "auxiliary_roots", "support_neighbors", "warmup_iterations",
            "root_refresh_interval", "diagnostic_interval",
        ):
            _positive(config, f"training.geometry_regularization.{key}")
        for key, default in (("root_views_per_refresh", 1), ("root_rays_per_view", 1024)):
            value = OmegaConf.select(geometry, key, default=default)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise ConfigValidationError(
                    f"training.geometry_regularization.{key} must be positive"
                )
        weights = (geometry.tangent_weight, geometry.curvature_variation_weight)
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 for value in weights):
            raise ConfigValidationError("geometry regularization weights must be non-negative numbers")
        if sum(weights) == 0:
            raise ConfigValidationError("geometry regularization weights cannot both be zero")
        _positive(config, "training.geometry_regularization.start_iteration", allow_zero=True)

    growing = OmegaConf.select(config, "training.surface_growing")
    if growing is not None and bool(OmegaConf.select(growing, "enabled", default=False)):
        if growing.strategy not in {
            "rendered", "geometric", "cached_roots", "observation_anchors",
            "depth_gap_anchors",
        }:
            raise ConfigValidationError(f"Unsupported surface_growing.strategy: {growing.strategy!r}")
        initialization = str(OmegaConf.select(growing, "initialization", default="interpolate"))
        if initialization not in {
            "interpolate", "zero_constraint", "conservative_split", "neutral"
        }:
            raise ConfigValidationError(
                f"Unsupported surface_growing.initialization: {initialization!r}"
            )
        blend = float(OmegaConf.select(growing, "zero_constraint_blend", default=1.0))
        if not 0.0 <= blend <= 1.0:
            raise ConfigValidationError(
                "training.surface_growing.zero_constraint_blend must be in [0, 1]"
            )
        radius_factor = float(OmegaConf.select(
            growing, "max_radius_growth_factor", default=0.0
        ))
        if 0.0 < radius_factor < 1.0:
            raise ConfigValidationError(
                "surface_growing.max_radius_growth_factor must be 0 or at least 1"
            )
        for key in ("from_iter", "until_iter", "interval", "n_rays", "max_new_points"):
            _positive(config, f"training.surface_growing.{key}", allow_zero=(key == "from_iter"))
        if growing.from_iter > growing.until_iter:
            raise ConfigValidationError("surface_growing.from_iter must not exceed until_iter")

    if require_source and not Path(config.scene.source_path).is_dir():
        raise ConfigValidationError(
            f"Dataset source directory not found: {config.scene.source_path}"
        )


def resolved_yaml(config: DictConfig) -> str:
    return OmegaConf.to_yaml(config, resolve=True)
