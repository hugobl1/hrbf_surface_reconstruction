# adapted from https://github.com/xxlong0/SparseNeuS/blob/main/evaluation/clean_mesh.py

import argparse
import os
from pathlib import Path
import shutil

if __package__:
    from .clean_mesh import clean_visible_faces
else:
    from clean_mesh import clean_visible_faces

BMVS_DIR = 'dataset/bmvs'


def clean_mesh_faces_outside_frustum(old_mesh_file, new_mesh_file, imgs_idx, scan_name,
                                     H=576, W=768, dataset_dir=BMVS_DIR):
    clean_visible_faces(old_mesh_file, new_mesh_file, Path(dataset_dir) / scan_name, imgs_idx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--base_dir', type=str, default='exp/bmvs/')
    parser.add_argument('--mesh_name', type=str, default='00040000.ply')
    parser.add_argument('--scan', type=str, default='bear')
    parser.add_argument('--dataset-dir', type=str, default=BMVS_DIR)

    args = parser.parse_args()
    base_dir = args.base_dir
    mesh_name = args.mesh_name
    scan = args.scan

    exp_dir = os.path.join(base_dir, f'{scan}')
    old_mesh_file = os.path.join(exp_dir, f'meshes/{mesh_name}')
    new_mesh_file = os.path.join(exp_dir, f'meshes/new_{scan}.ply')
    shutil.copy(old_mesh_file, os.path.join(exp_dir, f'meshes/old_{scan}.ply'))

    print("processing scan", scan)
    clean_mesh_faces_outside_frustum(
        old_mesh_file,
        new_mesh_file,
        None,
        scan,
        dataset_dir=args.dataset_dir,
    )
    print("finish processing scan", scan)
