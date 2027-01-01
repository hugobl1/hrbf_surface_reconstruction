#!/usr/bin/env python3
"""PGSR-inspired post-processing for controlled T&T mesh comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d


def keep_largest_components(mesh, count=1):
    labels, sizes, _ = mesh.cluster_connected_triangles()
    labels = np.asarray(labels)
    sizes = np.asarray(sizes)
    if labels.size == 0:
        return mesh
    cutoff = max(np.sort(sizes)[-count], 50)
    mesh.remove_triangles_by_mask(sizes[labels] < cutoff)
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    return mesh


def tsdf_from_first_hits(mesh, transforms_path, resolution_scale=0.5):
    meta = json.loads(Path(transforms_path).read_text())
    width = round(meta["w"] * resolution_scale)
    height = round(meta["h"] * resolution_scale)
    sx = width / meta["w"]
    sy = height / meta["h"]
    intrinsic = np.array(
        [[meta["fl_x"] * sx, 0.0, meta["cx"] * sx],
         [0.0, meta["fl_y"] * sy, meta["cy"] * sy],
         [0.0, 0.0, 1.0]], dtype=np.float64
    )

    bounds = np.asarray(meta["aabb_range"], dtype=np.float64)
    voxel_size = float(np.max(bounds[:, 1] - bounds[:, 0]) / 2048.0)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=4.0 * voxel_size,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tensor_mesh)
    black = o3d.geometry.Image(np.zeros((height, width, 3), dtype=np.uint8))

    for index, frame in enumerate(meta["frames"], start=1):
        camera_to_world = np.asarray(frame["transform_matrix"], dtype=np.float64)
        # The PGSR/NeRF transforms use OpenGL camera axes (-Z forward, +Y up),
        # whereas Open3D's pinhole and TSDF APIs use OpenCV axes (+Z forward,
        # +Y down).
        camera_to_world = camera_to_world @ np.diag([1.0, -1.0, -1.0, 1.0])
        world_to_camera = np.linalg.inv(camera_to_world)
        rays = scene.create_rays_pinhole(intrinsic, world_to_camera, width, height)
        hits = scene.cast_rays(rays)
        depth = hits["t_hit"].numpy()

        ray_directions = rays[:, :, 3:].numpy()
        ray_directions /= np.linalg.norm(ray_directions, axis=-1, keepdims=True)
        hit_normals = hits["primitive_normals"].numpy()
        normal_norm = np.linalg.norm(hit_normals, axis=-1, keepdims=True)
        valid = np.isfinite(depth) & (normal_norm[..., 0] > 0.0)
        hit_normals /= np.maximum(normal_norm, 1e-12)
        incidence = np.abs(np.sum(ray_directions * hit_normals, axis=-1))
        valid &= incidence >= np.cos(np.deg2rad(80.0))
        depth = np.where(valid, depth, 0.0).astype(np.float32)

        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            black,
            o3d.geometry.Image(depth),
            depth_scale=1.0,
            depth_trunc=20.0,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(
            rgbd,
            o3d.camera.PinholeCameraIntrinsic(
                width, height,
                intrinsic[0, 0], intrinsic[1, 1],
                intrinsic[0, 2], intrinsic[1, 2],
            ),
            world_to_camera,
        )
        if index % 25 == 0 or index == len(meta["frames"]):
            print(f"integrated {index}/{len(meta['frames'])} views", flush=True)

    return volume.extract_triangle_mesh()


def keep_first_hit_faces(mesh, transforms_path, resolution_scale=0.5):
    """Keep the union of faces seen first by at least one training ray."""
    meta = json.loads(Path(transforms_path).read_text())
    width = round(meta["w"] * resolution_scale)
    height = round(meta["h"] * resolution_scale)
    sx = width / meta["w"]
    sy = height / meta["h"]
    intrinsic = np.array(
        [[meta["fl_x"] * sx, 0.0, meta["cx"] * sx],
         [0.0, meta["fl_y"] * sy, meta["cy"] * sy],
         [0.0, 0.0, 1.0]], dtype=np.float64
    )

    tensor_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(tensor_mesh)
    visible = np.zeros(len(mesh.triangles), dtype=bool)
    invalid_id = o3d.t.geometry.RaycastingScene.INVALID_ID

    for index, frame in enumerate(meta["frames"], start=1):
        camera_to_world = np.asarray(frame["transform_matrix"], dtype=np.float64)
        camera_to_world = camera_to_world @ np.diag([1.0, -1.0, -1.0, 1.0])
        world_to_camera = np.linalg.inv(camera_to_world)
        rays = scene.create_rays_pinhole(
            intrinsic, world_to_camera, width, height
        )
        primitive_ids = scene.cast_rays(rays)["primitive_ids"].numpy().reshape(-1)
        primitive_ids = primitive_ids[primitive_ids != invalid_id]
        if primitive_ids.size:
            visible[np.unique(primitive_ids)] = True
        if index % 25 == 0 or index == len(meta["frames"]):
            print(
                f"processed {index}/{len(meta['frames'])} views; "
                f"visible faces={visible.sum()}/{len(visible)}",
                flush=True,
            )

    mesh.remove_triangles_by_mask(~visible)
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    return mesh


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_mesh", type=Path)
    parser.add_argument("output_mesh", type=Path)
    parser.add_argument(
        "--mode", choices=("largest", "tsdf", "visible"), required=True
    )
    parser.add_argument("--transforms", type=Path)
    args = parser.parse_args()

    mesh = o3d.io.read_triangle_mesh(str(args.input_mesh))
    before = (len(mesh.vertices), len(mesh.triangles))
    if args.mode in {"tsdf", "visible"}:
        if args.transforms is None:
            parser.error("--transforms is required for TSDF/visible modes")
    if args.mode == "tsdf":
        mesh = tsdf_from_first_hits(mesh, args.transforms)
        mesh = keep_largest_components(mesh, count=1)
    elif args.mode == "visible":
        mesh = keep_first_hit_faces(mesh, args.transforms)
    else:
        mesh = keep_largest_components(mesh, count=1)
    mesh.compute_vertex_normals()
    args.output_mesh.parent.mkdir(parents=True, exist_ok=True)
    if not o3d.io.write_triangle_mesh(str(args.output_mesh), mesh):
        raise RuntimeError(f"Could not write {args.output_mesh}")
    after = (len(mesh.vertices), len(mesh.triangles))
    print(f"vertices/triangles: {before} -> {after}")


if __name__ == "__main__":
    main()
