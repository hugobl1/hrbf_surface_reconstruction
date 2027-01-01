#!/usr/bin/env python3
"""Generate deterministic nested full-scene clouds for a T&T scene."""

import argparse
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement


DEFAULT_TARGETS = {
    "500k": 500_000,
    "1m": 1_000_000,
    "2m": 2_000_000,
}
SEED = 20260808


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("scene", nargs="?", default="Ignatius")
    parser.add_argument(
        "--phase", default="phase2",
        help="Label used in output names (for example phase2 or phase3).",
    )
    parser.add_argument(
        "--millions", nargs="+", type=int,
        help="Nested target sizes in millions (for example 1 2 3 4 5).",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.millions:
        if any(value <= 0 for value in args.millions):
            parser.error("--millions values must be positive")
        if len(set(args.millions)) != len(args.millions):
            parser.error("--millions values must be unique")
        targets = {
            f"{value}m": value * 1_000_000
            for value in sorted(args.millions)
        }
    else:
        targets = DEFAULT_TARGETS
    scene = Path("dataset/tanks_and_temples/tnt") / args.scene
    source = scene / f"{args.scene}_COLMAP.ply"
    vertices = PlyData.read(source)["vertex"].data
    xyz = np.column_stack((vertices["x"], vertices["y"], vertices["z"]))
    eligible = np.flatnonzero(np.isfinite(xyz).all(axis=1))
    largest = max(targets.values())
    if len(eligible) < largest:
        raise RuntimeError(
            f"Only {len(eligible)} finite points are available; {largest} requested"
        )

    rng = np.random.default_rng(args.seed)
    selected = rng.choice(eligible, size=largest, replace=False)
    for label, count in targets.items():
        output = scene / f"{args.scene}_COLMAP_{args.phase}_{label}_full.ply"
        subset = vertices[selected[:count]]
        PlyData([PlyElement.describe(subset, "vertex")], text=False).write(output)
        radii = np.linalg.norm(xyz[selected[:count]], axis=1)
        print(
            f"wrote {output}: {count} points; "
            f"median_radius={np.median(radii):.6f}; "
            f"outside15={(radii >= 15.0).sum()}"
        )


if __name__ == "__main__":
    main()
