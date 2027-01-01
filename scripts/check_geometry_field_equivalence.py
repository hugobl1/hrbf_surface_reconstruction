#!/usr/bin/env python3
"""Numerical parity check for eager and compiled geometry field backends."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.geometry_field import evaluate_local_field_with_backend


def clone_inputs(inputs):
    return [value.detach().clone().requires_grad_(True) for value in inputs]


def errors(reference, candidate):
    difference = (candidate - reference).abs()
    scale = reference.abs().clamp_min(1e-8)
    return {
        "max_abs": float(difference.max()),
        "mean_abs": float(difference.mean()),
        "max_relative": float((difference / scale).max()),
    }


def check_shape(batch, supports, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    query = torch.randn(batch, 3, generator=generator, device="cuda")
    positions = 0.4 * torch.randn(batch, supports, 3, generator=generator, device="cuda")
    radii = 0.45 + 0.15 * torch.rand(batch, supports, generator=generator, device="cuda")
    factor_a = -0.4 + 0.1 * torch.randn(batch, supports, generator=generator, device="cuda")
    beta = 0.5 * torch.randn(batch, supports, 3, generator=generator, device="cuda")
    base = [query, positions, radii, factor_a, beta]
    eager_inputs = clone_inputs(base)
    compiled_inputs = clone_inputs(base)
    eager_f, eager_g = evaluate_local_field_with_backend(*eager_inputs, backend="eager")
    compiled_f, compiled_g = evaluate_local_field_with_backend(
        *compiled_inputs, backend="compiled"
    )
    eager_objective = eager_f.square().mean() + eager_g.square().mean()
    compiled_objective = compiled_f.square().mean() + compiled_g.square().mean()
    eager_objective.backward()
    compiled_objective.backward()
    torch.cuda.synchronize()
    return {
        "batch": batch,
        "supports": supports,
        "field": errors(eager_f, compiled_f),
        "spatial_gradient": errors(eager_g, compiled_g),
        "objective": errors(eager_objective[None], compiled_objective[None]),
        "parameter_gradients": {
            name: errors(reference.grad, candidate.grad)
            for name, reference, candidate in zip(
                ("query", "positions", "radii", "factor_a", "beta"),
                eager_inputs,
                compiled_inputs,
            )
        },
    }


def main():
    rows = [
        check_shape(batch, 192, 20260804 + batch)
        for batch in (96, 128, 192, 768, 1024)
    ]
    limits = {"field": 2e-5, "spatial_gradient": 3e-5, "parameter_gradient": 2e-5}
    for row in rows:
        if row["field"]["max_abs"] > limits["field"]:
            raise AssertionError(row)
        if row["spatial_gradient"]["max_abs"] > limits["spatial_gradient"]:
            raise AssertionError(row)
        for metric in row["parameter_gradients"].values():
            if metric["max_abs"] > limits["parameter_gradient"]:
                raise AssertionError(row)
    print(json.dumps({"limits": limits, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
