"""Convert a Hermite reconstruction checkpoint to a PLY point cloud."""

import argparse
from pathlib import Path

import numpy as np
import torch

from scripts.ply import write_ply


MIN_CHECKPOINT_FIELDS = 14


def _as_numpy(value, name: str) -> np.ndarray:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"Checkpoint field {name!r} must be a torch.Tensor")
    return value.detach().cpu().numpy()


def _validate_shape(name: str, array: np.ndarray, expected: tuple[int, ...]) -> None:
    if array.shape != expected:
        raise ValueError(f"Expected {name} with shape {expected}, found {array.shape}")


def checkpoint_to_ply(checkpoint_path: Path, destination: Path) -> None:
    """Write the Hermite point-cloud fields from a checkpoint to ``destination``."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, (tuple, list)) or len(checkpoint) < MIN_CHECKPOINT_FIELDS:
        size = len(checkpoint) if isinstance(checkpoint, (tuple, list)) else "not a sequence"
        raise ValueError(
            "Unsupported checkpoint format: expected at least "
            f"{MIN_CHECKPOINT_FIELDS} fields, found {size}"
        )

    harmonic_number = int(checkpoint[0])
    positions = _as_numpy(checkpoint[1], "positions")
    rgb = _as_numpy(checkpoint[2], "rgb")
    spherical_harmonics = _as_numpy(checkpoint[3], "spherical_harmonics")
    factor_a = _as_numpy(checkpoint[4], "factor_a")
    factor_b = _as_numpy(checkpoint[5], "factor_b")
    radii = np.exp(_as_numpy(checkpoint[6], "log_radii"))
    normals = _as_numpy(checkpoint[7], "normals")
    sph_gauss_features = _as_numpy(checkpoint[8], "sph_gauss_features")
    bandwidth_sharpness = _as_numpy(checkpoint[9], "bandwidth_sharpness")
    lobe_axis = _as_numpy(checkpoint[10], "lobe_axis")
    num_sph_gauss = int(checkpoint[11])
    gradient_accum = _as_numpy(checkpoint[12], "xyz_gradient_accum_norm")

    if harmonic_number < 1:
        raise ValueError(f"harmonic_number must be at least 1, found {harmonic_number}")
    if num_sph_gauss < 0:
        raise ValueError(f"num_sph_gauss must be non-negative, found {num_sph_gauss}")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"Expected positions with shape (N, 3), found {positions.shape}")
    point_count = len(positions)
    _validate_shape("rgb", rgb, (point_count, 3))
    _validate_shape(
        "spherical_harmonics",
        spherical_harmonics,
        (point_count, 3, harmonic_number - 1),
    )
    _validate_shape("factor_a", factor_a, (point_count,))
    _validate_shape("factor_b", factor_b, (point_count,))
    _validate_shape("radii", radii, (point_count,))
    _validate_shape("normals", normals, (point_count, 3))
    _validate_shape(
        "sph_gauss_features",
        sph_gauss_features,
        (point_count, 3, num_sph_gauss),
    )
    _validate_shape(
        "bandwidth_sharpness",
        bandwidth_sharpness,
        (point_count, num_sph_gauss),
    )
    _validate_shape("lobe_axis", lobe_axis, (point_count, num_sph_gauss, 3))
    _validate_shape("xyz_gradient_accum_norm", gradient_accum, (point_count,))

    colors = np.concatenate((rgb[:, :, None], spherical_harmonics), axis=2)
    fields = ["x", "y", "z"]
    values = [positions]

    for channel, suffix in enumerate(("r", "g", "b")):
        for harmonic in range(harmonic_number):
            fields.append(f"sh{harmonic}{suffix}")
            values.append(colors[:, channel, harmonic])

    fields.extend(("factor_a", "factor_b", "sx", "nx", "ny", "nz"))
    values.extend((factor_a, factor_b, radii, normals))

    for channel, suffix in enumerate(("r", "g", "b")):
        for sph_gauss in range(num_sph_gauss):
            fields.append(f"sg{sph_gauss}{suffix}")
            values.append(sph_gauss_features[:, channel, sph_gauss])

    for sph_gauss in range(num_sph_gauss):
        fields.append(f"bandwidth_sharpness{sph_gauss}")
        values.append(bandwidth_sharpness[:, sph_gauss])

    for sph_gauss in range(num_sph_gauss):
        fields.extend(
            (
                f"lobe_{sph_gauss}x",
                f"lobe_{sph_gauss}y",
                f"lobe_{sph_gauss}z",
            )
        )
        values.append(lobe_axis[:, sph_gauss])

    fields.append("gradient_accum_norm")
    values.append(gradient_accum)
    if len(checkpoint) > 14:
        fields.append("global_scale")
        values.append(np.full(point_count, float(checkpoint[14]), dtype=np.float32))

    destination.parent.mkdir(parents=True, exist_ok=True)
    if not write_ply(str(destination), values, fields):
        raise RuntimeError(f"Failed to write PLY file: {destination}")
    print(f"Saved {len(positions)} points to {destination}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a Hermite checkpoint to a PLY point cloud.")
    parser.add_argument("-output", type=Path, required=True, help="Path to the trained scene output folder")
    parser.add_argument("-iter", type=int, required=True, help="Checkpoint iteration")
    parser.add_argument("-save_folder", type=Path, default=Path("saved_pc"), help="Output folder relative to the scene output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint_path = args.output / "models" / f"chkpnt{args.iter}.pth"
    destination = args.output / args.save_folder / f"point_cloud_iter{args.iter}.ply"
    checkpoint_to_ply(checkpoint_path, destination)


if __name__ == "__main__":
    main()
