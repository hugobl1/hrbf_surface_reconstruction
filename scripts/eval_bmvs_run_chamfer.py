import argparse
import os
import sys

sys.path.append(".")

import misc.clean_mesh_bmvs as clean_mesh_bmvs
from misc.bmvs_eval import eval_mesh
from misc.transform_mesh import transform_mesh


DEFAULT_BMVS_DIR = "dataset/bmvs"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", required=True)
    parser.add_argument(
        "--dataset-dir",
        default=DEFAULT_BMVS_DIR,
        help="Directory containing the BMVS scene folders.",
    )
    parser.add_argument("--scan", default="bear")
    parser.add_argument("--mesh_name", required=True)
    parser.add_argument("--bounding_sphere", type=float, default=1.0)
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Seed used to shuffle sampled points for Chamfer evaluation.",
    )
    parser.add_argument(
        "--randomize",
        action="store_true",
        help="Use a nondeterministic shuffle, matching the historical behavior.",
    )
    args = parser.parse_args()

    old_mesh = os.path.join(args.run_dir, "meshes", args.mesh_name)
    cleaned_name = f"new_{args.scan}.ply"
    cleaned_mesh = os.path.join(args.run_dir, "meshes", cleaned_name)
    evaluation_dir = os.path.join(args.run_dir, "evaluation")
    os.makedirs(evaluation_dir, exist_ok=True)
    ground_truth_path = os.path.join(evaluation_dir, "gt_pts_pruned.ply")

    clean_mesh_bmvs.clean_mesh_faces_outside_frustum(
        old_mesh,
        cleaned_mesh,
        None,
        args.scan,
        dataset_dir=args.dataset_dir,
    )
    scaled_name = transform_mesh(
        args.run_dir,
        args.dataset_dir,
        args.scan,
        cleaned_name,
        args.bounding_sphere,
        ground_truth_output=ground_truth_path,
    )
    seed = None if args.randomize else args.seed
    scores = eval_mesh(
        os.path.join("meshes", scaled_name),
        args.scan,
        args.run_dir,
        args.dataset_dir,
        scale=300,
        seed=seed,
        ground_truth_path=ground_truth_path,
    )
    print(f"Chamfer distance: {scores[0]}")


if __name__ == "__main__":
    main()
