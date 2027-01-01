from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
import logging

import numpy as np
import torch
from omegaconf import OmegaConf

from classes import point_cloud, scene
from scripts import ply as ply_utils


def _load_colored_ply_points(path: Path, max_points: int = 2_000_000) -> Dict[str, np.ndarray] | None:
    if not path.exists():
        return None

    data = ply_utils.read_ply(str(path))
    names = data.dtype.names or ()
    if not {"x", "y", "z"}.issubset(names):
        return None

    positions = np.vstack((data["x"], data["y"], data["z"])).T.astype(np.float32)
    if {"red", "green", "blue"}.issubset(names):
        colors = np.vstack((data["red"], data["green"], data["blue"])).T.astype(np.float32)
        if colors.max(initial=0.0) > 1.0:
            colors /= 255.0
    else:
        colors = np.full_like(positions, 0.85, dtype=np.float32)

    if positions.shape[0] > max_points:
        stride = int(np.ceil(positions.shape[0] / float(max_points)))
        positions = positions[::stride]
        colors = colors[::stride]

    return {"positions": positions, "colors": colors.astype(np.float32)}


def _maybe_transform_dtu_eval_points_to_scene(
    payload: Dict[str, np.ndarray],
    scene_source_path: Path | None,
) -> Dict[str, np.ndarray]:
    if scene_source_path is None:
        return payload
    if "dtu" not in {part.lower() for part in scene_source_path.parts}:
        return payload

    cameras_path = scene_source_path / "cameras_sphere.npz"
    if not cameras_path.exists():
        return payload

    cameras = np.load(str(cameras_path))
    if "scale_mat_0" not in cameras:
        return payload

    scale_mat = cameras["scale_mat_0"].astype(np.float32)
    scale = float(scale_mat[0, 0])
    translation = scale_mat[:3, 3]
    if abs(scale) < 1e-8:
        return payload

    payload = dict(payload)
    payload["positions"] = ((payload["positions"] - translation[None, :]) / scale).astype(np.float32)
    payload["transformed_from_eval_frame"] = True
    return payload


def _discover_chamfer_point_clouds(
    output_dir: Path,
    scene_source_path: Path | None = None,
    logger: Optional[logging.Logger] = None,
) -> Dict[str, Dict[str, np.ndarray]]:
    eval_dir = output_dir / "eval_visuals"
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for ply_path in sorted(eval_dir.glob("vis_*_s2d.ply")):
        payload = _load_colored_ply_points(ply_path)
        if payload is not None:
            out["reference"] = _maybe_transform_dtu_eval_points_to_scene(payload, scene_source_path)
            break
    for ply_path in sorted(eval_dir.glob("vis_*_d2s.ply")):
        payload = _load_colored_ply_points(ply_path)
        if payload is not None:
            out["prediction"] = _maybe_transform_dtu_eval_points_to_scene(payload, scene_source_path)
            break
    if out:
        msg = (
            "Chamfer point cloud colors: white->red = valid error magnitude, "
            "green = above max_dist/outlier, blue = outside DTU eval mask/bounds. "
            "Sources: reference=s2d STL/reference points, prediction=d2s sampled predicted mesh."
        )
        print(msg)
        for key, payload in out.items():
            count = payload["positions"].shape[0]
            transformed = bool(payload.get("transformed_from_eval_frame", False))
            src_msg = f"Loaded Chamfer {key} point cloud for GUI: {count} points, transformed_to_scene_frame={transformed}"
            print(src_msg)
    return out


def _parse_available_iterations(models_dir: Path, logger: Optional[logging.Logger] = None) -> List[int]:
    """
    Parse checkpoint iteration numbers from filenames in models_dir.
    Supports both .pt and .pth checkpoints:
        chkpnt500.pt
        chkpnt500.pth
    """
    iters: List[int] = []

    if not models_dir.exists() or not models_dir.is_dir():
        if logger:
            logger.warning("Models directory does not exist: %s", models_dir)
        return iters

    for p in models_dir.iterdir():
        if not p.is_file():
            continue
        if "chkpnt" not in p.name:
            continue
        if p.suffix not in {".pt", ".pth"}:
            continue

        try:
            it_val = int(p.stem.split("chkpnt", 1)[1])
            iters.append(it_val)
        except Exception:
            if logger:
                logger.debug("Skipping non-matching checkpoint name: %s", p.name)

    return sorted(set(iters))


def _to_uint8_images(cam_infos: list) -> List[np.ndarray]:
    """
    Convert camera original images from torch CxHxW in [0,1]
    to numpy uint8 HxWxC, vertically flipped for GUI display.
    """
    imgs: List[np.ndarray] = []

    for ci in cam_infos:
        arr = (
            ci.original_image
            .permute(1, 2, 0)
            .cpu()
            .numpy()[::-1, :, :]
            * 255.0
        ).clip(0, 255).astype(np.uint8)

        imgs.append(arr)

    return imgs


def load_from_output(
    output_dir: Path,
    *,
    device: torch.device | None = None,
    preload_images: bool = True,
    logger: Optional[logging.Logger] = None,
) -> Tuple[point_cloud.PointCloud, Dict[str, Any]]:
    """
    Load HRBF/RayGauss-style trained scene from an output folder.

    Important:
    - This function does NOT call restore_model.
      main_gui.py already does that after choosing the iteration.
    - It returns scene_data expected by GeometryState.init_state().
    """
    log = logger or logging.getLogger(__name__)
    output_dir = output_dir.resolve()

    cfg_path = output_dir / "config" / "config.yml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    cfg = OmegaConf.load(str(cfg_path))

    models_dir = output_dir / "models"
    available_iterations = _parse_available_iterations(models_dir, log)

    if not available_iterations:
        log.warning("No checkpoints found in %s", models_dir)

    dev = device or torch.device("cuda")
    pc = point_cloud.PointCloud(data_type="float32", device=dev)

    scene_kwargs = dict(
        config=cfg,
        pointcloud=pc,
        init_pc=False,
    )

    # HRBF code often uses train_resolution_scales.
    # Older RayGaussX code sometimes uses train_resolution_radii.
    if hasattr(cfg.scene, "train_resolution_scales"):
        scene_kwargs["train_resolution_scales"] = cfg.scene.train_resolution_scales
        scene_kwargs["test_resolution_scales"] = cfg.scene.test_resolution_scales
    elif hasattr(cfg.scene, "train_resolution_radii"):
        scene_kwargs["train_resolution_radii"] = cfg.scene.train_resolution_radii
        scene_kwargs["test_resolution_radii"] = cfg.scene.test_resolution_radii
    else:
        raise AttributeError(
            "config.scene must contain either train_resolution_scales/test_resolution_scales "
            "or train_resolution_radii/test_resolution_radii"
        )

    scn = scene.Scene(**scene_kwargs)

    train_cam_infos = scn.getTrainCameras()
    test_cam_infos = scn.getTestCameras()

    if preload_images:
        train_images = _to_uint8_images(train_cam_infos)
        test_images = _to_uint8_images(test_cam_infos)
    else:
        train_images = []
        test_images = []

    scene_data: Dict[str, Any] = {
        "config": cfg,
        "train_cam_infos": train_cam_infos,
        "test_cam_infos": test_cam_infos,
        "train_images": train_images,
        "test_images": test_images,
        "available_iterations": available_iterations,
        "path_available_iterations": str(models_dir),
        "live_metrics_path": str(output_dir / "train_results" / "metrics" / "live_metrics.tsv"),

        # Used by GUI params if present.
        "dt_step": float(getattr(cfg.scene, "dt", 0.005)),
        "dynamic_sampling": bool(getattr(cfg.scene, "dynamic_sampling", True)),
        "chamfer_point_clouds": _discover_chamfer_point_clouds(
            output_dir,
            Path(str(cfg.scene.source_path)) if hasattr(cfg.scene, "source_path") else None,
            log,
        ),
    }

    return pc, scene_data


def load_from_ply(
    ply_path: Path,
    *,
    device: torch.device | None = None,
) -> Tuple[point_cloud.PointCloud, Dict[str, Any]]:
    """Load a trained HRBF model without a dataset or camera poses."""
    ply_path = ply_path.resolve()

    if not ply_path.exists() or not ply_path.is_file():
        raise FileNotFoundError(f"PLY file not found: {ply_path}")

    dev = device or torch.device("cuda")
    pc = point_cloud.PointCloud(data_type="float32", device=dev)
    pc.load_from_rg_ply(str(ply_path))

    scene_data: Dict[str, Any] = {
        "dt_step": 0.005,
        "dynamic_sampling": True,
        "available_iterations": [],
        "path_available_iterations": "",
        "train_cam_infos": [],
        "test_cam_infos": [],
        "train_images": [],
        "test_images": [],
    }

    return pc, scene_data
