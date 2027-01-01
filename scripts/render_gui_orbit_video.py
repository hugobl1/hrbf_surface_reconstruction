import argparse
import logging
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import optix as ox
import cupy as cp
from PIL import Image, ImageDraw

from gui_utils.cuda_output_buffer import (
    BufferImageFormat,
    CudaOutputBuffer,
    CudaOutputBufferType,
)
from gui_utils.gui_state import GeometryState
from gui_utils.loaders import load_from_output
from gui_utils.state_handlers import launch_subframe, update_state
from optix_raycasting import optix_utils as u_ox


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render GUI/OptiX orbit videos without opening the interactive window."
    )
    parser.add_argument("-output", type=Path, required=True)
    parser.add_argument("-iter", type=int, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("videos"))
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=540)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--crf", type=int, default=18)
    parser.add_argument("--frames_per_mode", type=int, default=48)
    parser.add_argument("--frames_volume", type=int)
    parser.add_argument("--frames_surface_color", type=int)
    parser.add_argument("--frames_surface_neutral", type=int)
    parser.add_argument("--frames_surface_normals", type=int)
    parser.add_argument("--max_prim_slice", type=int, default=512)
    parser.add_argument("--turns", type=float, default=1.0)
    parser.add_argument("--no_labels", action="store_true")
    parser.add_argument(
        "--surface_crop",
        type=float,
        default=1.0,
        help="Centered image crop factor applied only to first-hit surface modes.",
    )
    parser.add_argument(
        "--neutral_3d_crop",
        action="store_true",
        help="For neutral first-hit mode, render only a 3D crop around the orbit target.",
    )
    parser.add_argument("--neutral_crop_radius_scale", type=float, default=0.25)
    parser.add_argument("--neutral_crop_height_scale", type=float, default=0.62)
    parser.add_argument("--neutral_crop_up_offset_scale", type=float, default=0.0)
    parser.add_argument(
        "--variant_preset",
        choices=["default", "higher_far"],
        default="default",
    )
    parser.add_argument(
        "--only_variant",
        choices=[
            "standard",
            "close",
            "high",
            "higher_far_a",
            "higher_far_b",
            "higher_far_c",
        ],
    )
    return parser.parse_args()


def uchar4_to_rgb(frame):
    arr = np.asarray(frame)
    rgb = np.stack((arr["x"], arr["y"], arr["z"]), axis=-1).astype(np.uint8, copy=False)
    return np.ascontiguousarray(rgb)


def add_label(rgb, text):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image, "RGBA")
    pad = 12
    try:
        bbox = draw.textbbox((0, 0), text)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        tw, th = draw.textsize(text)
    draw.rectangle((pad - 6, pad - 5, pad + tw + 8, pad + th + 7), fill=(0, 0, 0, 120))
    draw.text((pad, pad), text, fill=(245, 240, 230, 255))
    return np.asarray(image)


def center_crop_resize(rgb, factor):
    if factor <= 1.0:
        return rgb
    height, width = rgb.shape[:2]
    crop_w = max(1, int(round(width / factor)))
    crop_h = max(1, int(round(height / factor)))
    x0 = (width - crop_w) // 2
    y0 = (height - crop_h) // 2
    cropped = rgb[y0:y0 + crop_h, x0:x0 + crop_w]
    image = Image.fromarray(cropped)
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(image)


def estimate_scene_orbit(state):
    if not getattr(state, "train_cam_infos", None):
        bbox_min = np.asarray(state.params.bbox_min, dtype=np.float32)
        bbox_max = np.asarray(state.params.bbox_max, dtype=np.float32)
        target = (bbox_min + bbox_max) * 0.5
        axis_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        axis_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        radius = float(np.linalg.norm(bbox_max - bbox_min)) * 0.55
        return target, axis_a, axis_b, up, max(radius, 1e-3)

    centers = []
    directions = []
    ups = []
    for cam in state.train_cam_infos:
        R = cam.R
        T = cam.T
        centers.append(-R @ T)
        directions.append(R[:, 2])
        ups.append(-R[:, 1])
    centers = np.asarray(centers, dtype=np.float32)
    directions = np.asarray(directions, dtype=np.float32)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True).clip(min=1e-6)

    lhs = np.zeros((3, 3), dtype=np.float64)
    rhs = np.zeros(3, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.float64)
    for center, direction in zip(centers, directions):
        d = direction.astype(np.float64)
        projector = eye3 - np.outer(d, d)
        lhs += projector
        rhs += projector @ center.astype(np.float64)
    target = np.linalg.solve(lhs + 1e-6 * eye3, rhs).astype(np.float32)

    centered = centers - target[None, :]
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis_a = vh[0].astype(np.float32)
    axis_b = vh[1].astype(np.float32)
    up = np.cross(axis_a, axis_b)
    up /= np.linalg.norm(up).clip(min=1e-6)

    avg_up = np.mean(np.asarray(ups, dtype=np.float32), axis=0)
    if np.dot(up, avg_up) > 0:
        up = -up
        axis_b = -axis_b

    radius = float(np.median(np.linalg.norm(centered, axis=1)))
    return target, axis_a, axis_b, up.astype(np.float32), max(radius, 1e-3)


def set_orbit_camera(state, target, axis_a, axis_b, up, radius, angle, elevation_deg, fov_y):
    elevation = np.deg2rad(elevation_deg)
    eye = target + radius * np.cos(elevation) * (
        axis_a * np.cos(angle) + axis_b * np.sin(angle)
    )
    eye = eye + radius * np.sin(elevation) * up
    state.camera.eye = eye
    state.camera.look_at = target.astype(np.float32)
    state.camera.up = up.astype(np.float32)
    state.camera.fov_y = float(fov_y)
    state.camera_changed = True


def capture_render_context(state):
    params = state.params
    return {
        "num_prim": int(params.num_prim),
        "bbox_min": np.array(params.bbox_min, copy=True),
        "bbox_max": np.array(params.bbox_max, copy=True),
        "factor_a": int(params.factor_a),
        "factor_b": int(params.factor_b),
        "positions": int(params.positions),
        "radii": int(params.radii),
        "normals": int(params.normals),
        "trav_handle": int(params.trav_handle),
        "sbt": state.sbt,
    }


def apply_render_context(state, ctx):
    params = state.params
    params.num_prim = np.uint32(ctx["num_prim"])
    params.bbox_min = ctx["bbox_min"]
    params.bbox_max = ctx["bbox_max"]
    params.factor_a = ctx["factor_a"]
    params.factor_b = ctx["factor_b"]
    params.positions = ctx["positions"]
    params.radii = ctx["radii"]
    params.normals = ctx["normals"]
    params.trav_handle = ctx["trav_handle"]
    state.sbt = ctx["sbt"]
    params.subframe_index = 0


def make_neutral_3d_crop_context(state, target, axis_a, axis_b, up, base_radius, args):
    pre = state.pre_ctx
    positions = pre.positions
    target_cp = cp.asarray(target, dtype=cp.float32)
    axis_a_cp = cp.asarray(axis_a, dtype=cp.float32)
    axis_b_cp = cp.asarray(axis_b, dtype=cp.float32)
    up_cp = cp.asarray(up, dtype=cp.float32)

    rel = positions - target_cp
    coord_a = rel @ axis_a_cp
    coord_b = rel @ axis_b_cp
    coord_up = rel @ up_cp

    radius = float(base_radius) * float(args.neutral_crop_radius_scale)
    half_height = float(base_radius) * float(args.neutral_crop_height_scale)
    up_offset = float(base_radius) * float(args.neutral_crop_up_offset_scale)

    mask = (
        (coord_a * coord_a + coord_b * coord_b <= radius * radius)
        & (coord_up >= up_offset - half_height)
        & (coord_up <= up_offset + half_height)
    )
    indexes = cp.nonzero(mask)[0]
    if int(indexes.size) == 0:
        raise RuntimeError("The neutral 3D crop selected no primitives.")

    cropped_positions = cp.ascontiguousarray(pre.positions[indexes])
    cropped_radii = cp.ascontiguousarray(pre.radii[indexes])
    cropped_normals = cp.ascontiguousarray(pre.normals[indexes])
    cropped_factor_a = cp.ascontiguousarray(pre.factor_a[indexes])
    cropped_factor_b = cp.ascontiguousarray(pre.factor_b[indexes])

    bboxes = u_ox.compute_spheres_bbox(cropped_positions, cropped_radii)
    bbox_min = bboxes[:, :3].min(axis=0).get()
    bbox_max = bboxes[:, 3:].max(axis=0).get()
    gas = u_ox.create_acceleration_structure(state.ctx, bboxes)
    sbt = u_ox.create_sbt(
        program_grps=state.program_grps_first_hit,
        positions=cropped_positions,
        radii=cropped_radii,
        beta_vec=cropped_normals,
    )

    # Keep all cropped GPU buffers alive for as long as the context is used.
    return {
        "num_prim": int(cropped_positions.shape[0]),
        "bbox_min": bbox_min,
        "bbox_max": bbox_max,
        "factor_a": cropped_factor_a.data.ptr,
        "factor_b": cropped_factor_b.data.ptr,
        "positions": cropped_positions.data.ptr,
        "radii": cropped_radii.data.ptr,
        "normals": cropped_normals.data.ptr,
        "trav_handle": gas.handle,
        "sbt": sbt,
        "_keepalive": (
            indexes,
            cropped_positions,
            cropped_radii,
            cropped_normals,
            cropped_factor_a,
            cropped_factor_b,
            bboxes,
            gas,
        ),
    }


def build_state(args):
    logging.basicConfig(level=logging.INFO)
    log = logging.getLogger("render_gui_orbit_video")

    pointcloud, data_init = load_from_output(args.output, preload_images=False, logger=log)
    if args.iter not in data_init["available_iterations"]:
        nearest = min(data_init["available_iterations"], key=lambda it: abs(it - args.iter))
        log.warning("Iteration %s not found; using nearest %s", args.iter, nearest)
        args.iter = nearest
    pointcloud.restore_model(iteration=args.iter, checkpoint_folder=data_init["path_available_iterations"])

    state = GeometryState()
    state.init_state(
        args.max_prim_slice,
        args.width,
        args.height,
        args.iter,
        pointcloud,
        data_init,
        log,
        {
            "exception_flags": ox.ExceptionFlags.NONE,
            "debug_level": ox.CompileDebugLevel.MINIMAL,
            "opt_level": ox.CompileOptimizationLevel.LEVEL_3,
        },
        gui_mode=1,
        render_mode="volume",
        surface_shading="color",
    )
    return state


def render_variant(state, output_path, args, name, radius_scale, elevation_deg, fov_y, phase):
    target, axis_a, axis_b, up, base_radius = estimate_scene_orbit(state)
    radius = base_radius * radius_scale

    output_buffer = CudaOutputBuffer(
        CudaOutputBufferType.CUDA_DEVICE,
        BufferImageFormat.UCHAR4,
        int(state.params.width),
        int(state.params.height),
    )

    frames_volume = args.frames_volume or args.frames_per_mode
    frames_surface_color = args.frames_surface_color or args.frames_per_mode
    frames_surface_neutral = args.frames_surface_neutral or args.frames_per_mode
    frames_surface_normals = args.frames_surface_normals or args.frames_per_mode
    segments = [
        ("volume", "color", "volume", frames_volume),
        ("first_hit", "color", "surface coloree", frames_surface_color),
        ("first_hit", "neutral", "surface normals", frames_surface_neutral),
        ("first_hit", "normals", "gradient normals", frames_surface_normals),
    ]
    total_frames = sum(segment[3] for segment in segments)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{int(state.params.width)}x{int(state.params.height)}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(args.fps),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(args.crf),
        str(output_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    try:
        frame_idx = 0
        neutral_crop_ctx = None
        for render_mode, shading, label, segment_frames in segments:
            state.set_render_mode(render_mode)
            state.set_surface_shading(shading)
            full_ctx = None
            if render_mode == "first_hit" and shading == "neutral" and args.neutral_3d_crop:
                full_ctx = capture_render_context(state)
                if neutral_crop_ctx is None:
                    neutral_crop_ctx = make_neutral_3d_crop_context(
                        state, target, axis_a, axis_b, up, base_radius, args
                    )
                    print(
                        "Neutral 3D crop primitives: "
                        f"{neutral_crop_ctx['num_prim']} / {full_ctx['num_prim']}"
                    )
                apply_render_context(state, neutral_crop_ctx)
            for local_idx in range(segment_frames):
                t = frame_idx / max(total_frames, 1)
                angle = phase + 2.0 * np.pi * args.turns * t
                set_orbit_camera(state, target, axis_a, axis_b, up, radius, angle, elevation_deg, fov_y)
                update_state(output_buffer, state)
                launch_subframe(output_buffer, state)
                rgb = uchar4_to_rgb(output_buffer.get_host_buffer())
                if render_mode == "first_hit" and not (
                    shading == "neutral" and args.neutral_3d_crop
                ):
                    rgb = center_crop_resize(rgb, args.surface_crop)
                if not args.no_labels:
                    rgb = add_label(rgb, f"{name} - {label}")
                proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
                state.params.subframe_index = state.params.subframe_index + 1
                frame_idx += 1
            if full_ctx is not None:
                apply_render_context(state, full_ctx)
    finally:
        if proc.stdin:
            proc.stdin.close()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}")


def main():
    args = parse_args()
    state = build_state(args)

    if args.variant_preset == "higher_far":
        variants = [
            ("higher_far_a", 1.30, -14.0, 34.0, 0.0),
            ("higher_far_b", 1.45, -18.0, 39.0, np.pi / 6.0),
            ("higher_far_c", 1.62, -24.0, 31.0, np.pi / 4.0),
        ]
    else:
        variants = [
            ("standard", 1.00, 8.0, 36.0, 0.0),
            ("close", 0.78, 7.0, 42.0, np.pi / 8.0),
            ("high", 1.05, 18.0, 38.0, np.pi / 5.0),
        ]
    if args.only_variant is not None:
        variants = [variant for variant in variants if variant[0] == args.only_variant]

    for name, radius_scale, elevation_deg, fov_y, phase in variants:
        out_path = args.out_dir / f"{args.output.name}_orbit_{name}_modes_iter{args.iter}.mp4"
        print(f"Rendering {out_path}")
        render_variant(state, out_path, args, name, radius_scale, elevation_deg, fov_y, phase)


if __name__ == "__main__":
    main()
