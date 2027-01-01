#!/usr/bin/env python3
"""Prepare one Tanks and Temples scene with the validated PGSR COLMAP protocol."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh


ROOT = Path(__file__).resolve().parents[1]
MODEL_FILES = ("cameras.bin", "images.bin", "points3D.bin", "frames.bin", "rigs.bin")


def run(command: list[str], log) -> None:
    log.write("\n$ " + " ".join(command) + "\n")
    log.flush()
    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def normalize_sparse_layout(scene: Path) -> Path:
    """Normalize COLMAP's direct sparse output to the reader's sparse/0 layout."""
    sparse = scene / "sparse"
    nested = sparse / "0"
    if (sparse / "cameras.bin").is_file() and not (nested / "cameras.bin").is_file():
        nested.mkdir(exist_ok=True)
        for name in MODEL_FILES:
            source = sparse / name
            if source.exists():
                source.replace(nested / name)
    return nested


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scene")
    parser.add_argument(
        "--pgsr", default=os.environ.get("PGSR_PATH"),
        help="Path to the PGSR checkout containing preprocessing utilities (or set PGSR_PATH).",
    )
    args = parser.parse_args()
    scene = ROOT / "dataset/tanks_and_temples/tnt" / args.scene
    if not args.pgsr:
        parser.error("--pgsr is required unless PGSR_PATH is set")
    pgsr_root = Path(args.pgsr).expanduser().resolve()
    pgsr_preprocess = pgsr_root / "scripts/preprocess"
    if not scene.is_dir() or not (scene / "images_raw").is_dir():
        raise SystemExit(f"Missing scene or images_raw: {scene}")
    if not pgsr_preprocess.is_dir():
        raise SystemExit(f"Missing PGSR preprocessing directory: {pgsr_preprocess}")

    sys.path.insert(0, str(pgsr_preprocess))
    sys.path.insert(0, str(pgsr_root))
    from convert_data_to_json import export_to_json
    from convert_tnt import (
        align_gt_with_cam,
        compute_bound,
        convert_cam_dict_to_pinhole_dict,
        create_init_files,
        load_COLMAP_poses,
        load_transformation,
    )
    from read_write_model import read_model

    final_model = normalize_sparse_layout(scene)
    if (
        (scene / "images").is_dir()
        and (final_model / "cameras.bin").is_file()
        and (scene / "transforms.json").is_file()
    ):
        print(f"{args.scene}: already prepared")
        return

    log_path = scene / "prepare_pgsr.log"
    database = scene / "database.db"
    pose_init = scene / "pose_init"
    triangulated = scene / "sparse_pre_ba"
    adjusted = scene / "sparse_ba"
    pinhole = scene / "pinhole_dict.json"
    with log_path.open("a", encoding="utf-8") as log:
        if not database.exists():
            run([
                "colmap", "feature_extractor",
                "--database_path", str(database),
                "--image_path", str(scene / "images_raw"),
                "--ImageReader.camera_model", "RADIAL",
                "--ImageReader.single_camera", "true",
                "--SiftExtraction.use_gpu", "true",
                "--SiftExtraction.num_threads", "32",
            ], log)
            run([
                "colmap", "sequential_matcher",
                "--database_path", str(database),
                "--SiftMatching.use_gpu", "true",
            ], log)

        if not (triangulated / "cameras.bin").is_file():
            poses = load_COLMAP_poses(
                scene / f"{args.scene}_COLMAP_SfM.log", scene / "images_raw"
            )
            convert_cam_dict_to_pinhole_dict(poses, pinhole)
            pose_init.mkdir(exist_ok=True)
            create_init_files(str(pinhole), str(database), str(pose_init))
            triangulated.mkdir(exist_ok=True)
            run([
                "colmap", "point_triangulator",
                "--database_path", str(database),
                "--image_path", str(scene / "images_raw"),
                "--input_path", str(pose_init),
                "--output_path", str(triangulated),
                "--Mapper.tri_ignore_two_view_tracks", "true",
            ], log)

        if not (adjusted / "cameras.bin").is_file():
            adjusted.mkdir(exist_ok=True)
            run([
                "colmap", "bundle_adjuster",
                "--input_path", str(triangulated),
                "--output_path", str(adjusted),
                "--BundleAdjustment.refine_rig_from_world", "false",
                "--BundleAdjustment.refine_sensor_from_rig", "false",
            ], log)

        if not (final_model / "cameras.bin").is_file():
            existing_sparse = scene / "sparse"
            if existing_sparse.exists():
                raise RuntimeError(
                    f"Refusing to overwrite incomplete sparse directory: {existing_sparse}"
                )
            run([
                "colmap", "image_undistorter",
                "--image_path", str(scene / "images_raw"),
                "--input_path", str(adjusted),
                "--output_path", str(scene),
                "--output_type", "COLMAP",
            ], log)
            final_model = normalize_sparse_layout(scene)

    transform = load_transformation(scene / f"{args.scene}_trans.txt")
    gt = trimesh.load(scene / f"{args.scene}.ply", process=False).vertices
    aligned = align_gt_with_cam(np.asarray(gt), transform)
    center, radius, bounding_box = compute_bound(aligned[::100])
    cameras, images, _ = read_model(str(final_model), ext=".bin")
    export_to_json(
        cameras, images, bounding_box, list(center), radius,
        str(scene / "transforms.json"),
    )
    print(f"{args.scene}: preparation complete ({len(images)} registered images)")


if __name__ == "__main__":
    main()
