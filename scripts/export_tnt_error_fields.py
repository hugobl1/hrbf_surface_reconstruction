#!/usr/bin/env python3
"""Export the two directional Tanks and Temples evaluation error fields."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from plyfile import PlyData, PlyElement


ROOT = Path(__file__).resolve().parents[1]
TOOLBOX = ROOT / "third_party" / "tanks_and_temples_evaluation"
sys.path.insert(0, str(TOOLBOX))

from config import scenes_tau_dict  # noqa: E402
from registration import (  # noqa: E402
    read_trajectory,
    registration_unif,
    registration_vol_ds,
    trajectory_alignment,
)


def write_scalar_ply(path: Path, cloud: o3d.geometry.PointCloud,
                     distances: np.ndarray, threshold: float) -> None:
    points = np.asarray(cloud.points, dtype=np.float32)
    normals = np.asarray(cloud.normals, dtype=np.float32)
    clipped = np.minimum(distances / (3.0 * threshold), 1.0)
    colors = (plt.get_cmap("turbo")(clipped)[:, :3] * 255.0).astype(np.uint8)

    dtype = [
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("distance", "<f4"), ("distance_over_tau", "<f4"),
        ("outside_tau", "u1"),
    ]
    vertices = np.empty(len(points), dtype=dtype)
    for axis, values in zip(("x", "y", "z"), points.T):
        vertices[axis] = values
    for axis, values in zip(("nx", "ny", "nz"), normals.T):
        vertices[axis] = values
    for channel, values in zip(("red", "green", "blue"), colors.T):
        vertices[channel] = values
    vertices["distance"] = distances.astype(np.float32)
    vertices["distance_over_tau"] = (distances / threshold).astype(np.float32)
    vertices["outside_tau"] = (distances >= threshold).astype(np.uint8)
    PlyData([PlyElement.describe(vertices, "vertex")], text=False).write(path)


def summarize(distances: np.ndarray, threshold: float) -> dict[str, object]:
    quantiles = (0.5, 0.75, 0.9, 0.95, 0.99, 0.999)
    return {
        "point_count": int(len(distances)),
        "mean_distance": float(np.mean(distances)),
        "rms_distance": float(np.sqrt(np.mean(np.square(distances)))),
        "max_distance": float(np.max(distances)),
        "fraction_inside_tau": float(np.mean(distances < threshold)),
        "fraction_outside_tau": float(np.mean(distances >= threshold)),
        "quantiles": {
            str(q): float(value)
            for q, value in zip(quantiles, np.quantile(distances, quantiles))
        },
        "fractions_over_multiples_of_tau": {
            str(multiplier): float(np.mean(distances >= multiplier * threshold))
            for multiplier in (1, 2, 3, 5, 10)
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--traj-path", type=Path, required=True)
    parser.add_argument("--mesh-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=12_800_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    scene = args.dataset_dir.resolve().name
    threshold = float(scenes_tau_dict[scene])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    if hasattr(o3d.utility, "random"):
        o3d.utility.random.seed(args.seed)

    mesh = o3d.io.read_triangle_mesh(str(args.mesh_path))
    mesh.remove_unreferenced_vertices()
    reconstruction = mesh.sample_points_uniformly(args.sample_count)
    ground_truth = o3d.io.read_point_cloud(str(args.dataset_dir / f"{scene}.ply"))
    crop = o3d.visualization.read_selection_polygon_volume(
        str(args.dataset_dir / f"{scene}.json")
    )

    gt_transform = np.loadtxt(args.dataset_dir / f"{scene}_trans.txt")
    trajectory = read_trajectory(str(args.traj_path))
    gt_trajectory = read_trajectory(
        str(args.dataset_dir / f"{scene}_COLMAP_SfM.log")
    )
    initial = trajectory_alignment(
        str(args.dataset_dir / f"{scene}_mapping_reference.txt"),
        trajectory,
        gt_trajectory,
        gt_transform,
        scene,
    )
    coarse = registration_vol_ds(
        reconstruction, ground_truth, initial, crop,
        threshold, threshold * 80.0, 20,
    )
    fine = registration_vol_ds(
        reconstruction, ground_truth, coarse.transformation, crop,
        threshold / 2.0, threshold * 20.0, 20,
    )
    final = registration_unif(
        reconstruction, ground_truth, fine.transformation, crop,
        2.0 * threshold, 20,
    )

    evaluated = copy.deepcopy(reconstruction)
    evaluated.transform(final.transformation)
    evaluated = crop.crop_point_cloud(evaluated).voxel_down_sample(threshold / 2.0)
    evaluated.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=20)
    )
    gt_evaluated = crop.crop_point_cloud(
        copy.deepcopy(ground_truth)
    ).voxel_down_sample(threshold / 2.0)
    gt_evaluated.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=20)
    )

    precision_distances = np.asarray(
        evaluated.compute_point_cloud_distance(gt_evaluated), dtype=np.float64
    )
    recall_distances = np.asarray(
        gt_evaluated.compute_point_cloud_distance(evaluated), dtype=np.float64
    )
    precision = float(np.mean(precision_distances < threshold))
    recall = float(np.mean(recall_distances < threshold))
    fscore = 2.0 * precision * recall / (precision + recall)

    write_scalar_ply(
        args.out_dir / f"{scene}_reconstruction_precision_errors.ply",
        evaluated,
        precision_distances,
        threshold,
    )
    write_scalar_ply(
        args.out_dir / f"{scene}_ground_truth_recall_errors.ply",
        gt_evaluated,
        recall_distances,
        threshold,
    )
    report = {
        "scene": scene,
        "seed": args.seed,
        "sample_count": args.sample_count,
        "distance_threshold_tau": threshold,
        "precision": precision,
        "recall": recall,
        "fscore": fscore,
        "alignment_transformation": final.transformation.tolist(),
        "reconstruction_to_ground_truth": summarize(
            precision_distances, threshold
        ),
        "ground_truth_to_reconstruction": summarize(
            recall_distances, threshold
        ),
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
