# adapted from https://github.com/xxlong0/SparseNeuS/blob/main/evaluation/clean_mesh.py

import argparse
import os
from pathlib import Path
import shutil

import cv2 as cv
import numpy as np
import torch
import trimesh


def _ordered_mesh(path):
    # Give ray tracing and seeded Chamfer sampling the same input for dense
    # and block extraction. Preserve the corner order used by the sampler.
    mesh = trimesh.load(path, process=False)
    vertices, inverse = np.unique(mesh.vertices, axis=0, return_inverse=True)
    faces = inverse.reshape(-1)[mesh.faces]
    return trimesh.Trimesh(vertices, faces[np.lexsort(faces.T[::-1])])


def _mask_rays(projection, mask):
    intrinsic, rotation, center, *_ = cv.decomposeProjectionMatrix(projection[:3, :])
    intrinsic = torch.as_tensor(intrinsic / intrinsic[2, 2], dtype=torch.float32)
    rotation = torch.as_tensor(rotation.T, dtype=torch.float32)
    origin = (center[:3, 0] / center[3, 0]).astype(np.float32)

    y, x = np.nonzero(mask > 128)
    pixels = torch.from_numpy(np.stack([x, y, np.ones_like(x)], axis=1)).float()
    directions = (torch.inverse(intrinsic) @ pixels[:, :, None]).squeeze(-1)
    directions /= torch.linalg.norm(directions, dim=1, keepdim=True)
    return origin, (rotation @ directions[:, :, None]).squeeze(-1).numpy()


def clean_visible_faces(old_mesh_file, new_mesh_file, scene_dir, imgs_idx,
                        mask_dilated_size=0, min_faces=500):
    """Keep connected components of faces hit first through at least one mask."""
    masks = sorted((scene_dir / 'mask').glob('[!.]*.png'))
    if not masks:
        raise FileNotFoundError(f'No PNG masks found in {scene_dir / "mask"}')
    with np.load(scene_dir / 'cameras_sphere.npz') as cameras:
        count = sum(key.removeprefix('world_mat_').isdigit() for key in cameras.files)
        if count != len(masks):
            raise ValueError(f'{scene_dir}: camera count {count} differs from mask count {len(masks)}')
        projections = [cameras[f'world_mat_{i}'] for i in range(count)]

    mesh = _ordered_mesh(old_mesh_file)
    intersector = trimesh.ray.ray_pyembree.RayMeshIntersector(mesh)
    visible = np.zeros(len(mesh.faces), dtype=bool)
    if mask_dilated_size:
        kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (mask_dilated_size,) * 2)
    if imgs_idx is None:
        imgs_idx = range(count)
    for i in imgs_idx:
        image = cv.imread(str(masks[i]))
        if image is None:
            raise ValueError(f'Cannot read mask {masks[i]}')
        mask = image[:, :, 0]
        if mask_dilated_size:
            mask = cv.dilate(mask, kernel)
        origin, directions = _mask_rays(projections[i], mask)
        for start in range(0, len(directions), 5120):
            rays = directions[start:start + 5120]
            hits = intersector.intersects_first(np.broadcast_to(origin, rays.shape), rays)
            visible[hits[hits >= 0]] = True

    print(f'Surfaces/Kept: {len(mesh.faces)}/{visible.sum()}')
    mesh.update_faces(visible)
    components = trimesh.graph.connected_components(mesh.face_adjacency, min_len=min_faces)
    if not components:
        raise ValueError(f'{scene_dir}: no visible component with at least {min_faces} faces')
    mesh.update_faces(np.sort(np.concatenate(components)))
    mesh.remove_unreferenced_vertices()
    mesh.export(new_mesh_file)


def clean_mesh_faces_outside_frustum(old_mesh_file, new_mesh_file, imgs_idx, scan, dataset_dir,
                                     H=1200, W=1600, mask_dilated_size=11,
                                     isolated_face_num=500, keep_largest=True):
    clean_visible_faces(old_mesh_file, new_mesh_file, Path(dataset_dir) / f'dtu_scan{scan}',
                        imgs_idx, mask_dilated_size, isolated_face_num)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_dir', type=str, default='exp/dtu/')
    parser.add_argument('--mesh_name', type=str, default='00040000.ply')
    parser.add_argument('--scan', type=int, default=24)
    parser.add_argument('--dataset_dir', type=str, default='dataset/dtu')

    args = parser.parse_args()
    base_dir = args.base_dir
    mesh_name = args.mesh_name
    scan = args.scan

    exp_dir = os.path.join(base_dir, f'dtu_scan{scan}')
    old_mesh_file = os.path.join(exp_dir, f'meshes/{mesh_name}')
    new_mesh_file = os.path.join(exp_dir, f'meshes/new_{scan}.ply')
    shutil.copy(old_mesh_file, os.path.join(exp_dir, f'meshes/old_{scan}.ply'))

    print("processing scan%d" % scan)
    clean_mesh_faces_outside_frustum(
        old_mesh_file,
        new_mesh_file,
        None,
        scan,
        args.dataset_dir,
        mask_dilated_size=11,
    )
    print("finish processing scan%d" % scan)
