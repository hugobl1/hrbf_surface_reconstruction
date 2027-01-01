import cv2
import numpy as np
import pytest
import trimesh

from misc.clean_mesh import clean_visible_faces
from misc.transform_mesh import transform_mesh


def test_visibility_keeps_first_hit_and_ignores_face_order(tmp_path):
    # Both foreground rays hit the front square. No miss (-1) precedes face 0.
    (tmp_path / 'mask').mkdir()
    (tmp_path / 'mask/._000.png').touch()  # Hidden metadata present in DTU scan 55.
    cv2.imwrite(str(tmp_path / 'mask/000.png'), np.array([[255, 255, 0]], dtype=np.uint8))
    np.savez(tmp_path / 'cameras_sphere.npz', world_mat_0=np.eye(4), world_mat_inv_0=np.eye(4))
    vertices = np.array([[-1, -1, 1], [2, -1, 1], [2, 1, 1], [-1, 1, 1]])
    vertices = np.vstack([vertices, vertices * 2])
    faces = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    for order, triangles in [(np.arange(8), faces), (np.arange(8)[::-1], faces[::-1])]:
        mesh = trimesh.Trimesh(vertices[order], order[triangles], process=False)
        mesh.export(tmp_path / 'raw.ply')
        clean_visible_faces(tmp_path / 'raw.ply', tmp_path / 'clean.ply', tmp_path, None, min_faces=2)
        clean = trimesh.load(tmp_path / 'clean.ply', process=False)
        np.testing.assert_array_equal(clean.triangles, vertices[faces[:2]])


def test_reject_incomplete_masks(tmp_path):
    (tmp_path / 'mask').mkdir()
    (tmp_path / 'mask/000.png').touch()
    np.savez(tmp_path / 'cameras_sphere.npz', world_mat_0=np.eye(4), world_mat_1=np.eye(4))
    with pytest.raises(ValueError, match='camera count 2 differs from mask count 1'):
        clean_visible_faces(None, None, tmp_path, None)


def test_bmvs_crop_in_normalized_coordinates(tmp_path):
    scene = tmp_path / 'bear'
    scene.mkdir()
    (tmp_path / 'meshes').mkdir()
    scale = np.diag([2., 2., 2., 1.])
    scale[:3, 3] = [3., 4., 5.]
    np.savez(scene / 'cameras_sphere.npz', scale_mat_0=scale)
    xyz = np.array([[0, 0, 0], [.5, 0, 0], [0, .5, 0], [1, 0, 0]])
    trimesh.PointCloud(xyz).export(scene / 'gt_pts.ply')
    mesh = trimesh.Trimesh(xyz * 2 + scale[:3, 3], [[0, 1, 2], [1, 3, 2]])
    mesh.export(tmp_path / 'meshes/raw.ply')
    reference = tmp_path / 'evaluation/gt_pts_pruned.ply'
    scaled = transform_mesh(tmp_path, tmp_path, 'bear', 'raw.ply', ground_truth_output=reference)
    np.testing.assert_allclose(trimesh.load(tmp_path / 'meshes' / scaled).triangles, xyz[None, :3])
    np.testing.assert_allclose(trimesh.load(reference).vertices, xyz[:3])
    assert not (scene / 'gt_pts_pruned.ply').exists()
