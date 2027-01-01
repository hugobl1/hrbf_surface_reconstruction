# adapted from https://github.com/xxlong0/SparseNeuS/blob/main/evaluation/clean_mesh.py

import numpy as np
import os
import trimesh

import argparse

BMVS_DIR = 'dataset/bmvs'


def transform_mesh(
        run_dir,
        dataset_dir,
        scan,
        mesh_name,
        bounding_sphere=1.0,
        ground_truth_output=None,
):
    """Transform and crop a reconstructed mesh and its BMVS reference cloud."""
    mesh_path = os.path.join(run_dir, 'meshes', mesh_name)
    mesh = trimesh.load(mesh_path)

    with np.load(os.path.join(dataset_dir, scan, 'cameras_sphere.npz')) as cameras:
        scale_mat = cameras['scale_mat_0']

    mesh.vertices = (mesh.vertices - scale_mat[:3, 3][None]) / scale_mat[0, 0]
    mask = np.linalg.norm(mesh.vertices, axis=1) < bounding_sphere
    face_mask = mask[mesh.faces].all(axis=1)
    mesh.update_faces(face_mask)
    mesh.remove_unreferenced_vertices()

    scaled_name = mesh_name.replace('.ply', '_scaled.ply')
    mesh.export(os.path.join(run_dir, 'meshes', scaled_name))

    mesh_gt = trimesh.load(os.path.join(dataset_dir, scan, 'gt_pts.ply'))
    mask = np.linalg.norm(mesh_gt.vertices, axis=1) < bounding_sphere
    mesh_gt.vertices = mesh_gt.vertices[mask]
    if ground_truth_output is None:
        ground_truth_output = os.path.join(dataset_dir, scan, 'gt_pts_pruned.ply')
    ground_truth_dir = os.path.dirname(ground_truth_output)
    if ground_truth_dir:
        os.makedirs(ground_truth_dir, exist_ok=True)
    mesh_gt.export(ground_truth_output)
    return scaled_name


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_dir', type=str, default='exp/bmvs/')
    parser.add_argument('--mesh_name', type=str, default='00040000.ply')
    parser.add_argument('--scan', type=str, default='bear')
    parser.add_argument('--bounding_sphere', type=float, default=1.0)
    parser.add_argument('--dataset-dir', type=str, default=BMVS_DIR)
    parser.add_argument('--ground-truth-output', default=None)

    args = parser.parse_args()
    base_dir = args.base_dir
    mesh_name = args.mesh_name
    scan = args.scan

    transform_mesh(
        os.path.join(base_dir, scan),
        args.dataset_dir,
        scan,
        mesh_name,
        args.bounding_sphere,
        ground_truth_output=args.ground_truth_output,
    )
