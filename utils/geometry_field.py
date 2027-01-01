"""Local HRBF field evaluation backends used by geometry regularization."""

from __future__ import annotations

import torch


SUPPORTED_FIELD_BACKENDS = ("eager", "compiled")


def evaluate_local_field(query, positions, radii, factor_a, beta):
    """Evaluate the truncated HRBF value and analytic spatial gradient."""
    delta = query[:, None, :] - positions
    dist2 = torch.sum(delta * delta, dim=2)
    r2 = radii * radii
    active = dist2 <= 9.0 * r2
    weight = torch.exp(-dist2 / (2.0 * r2)) / (2.0 * torch.pi)
    h = factor_a + torch.sum(delta * beta, dim=2) / radii
    f = 0.5 + torch.where(active, weight * h, torch.zeros_like(weight)).sum(dim=1)
    gradient_terms = weight[:, :, None] * (
        beta / radii[:, :, None] - h[:, :, None] * delta / r2[:, :, None]
    )
    gradient = torch.where(
        active[:, :, None], gradient_terms, torch.zeros_like(gradient_terms)
    ).sum(dim=1)
    return f, gradient


_compiled_local_field = torch.compile(
    evaluate_local_field,
    dynamic=True,
    fullgraph=True,
)


def evaluate_local_field_with_backend(
    query, positions, radii, factor_a, beta, backend="compiled"
):
    if backend not in SUPPORTED_FIELD_BACKENDS:
        raise ValueError(
            f"Unsupported geometry field backend {backend!r}; expected one of "
            f"{SUPPORTED_FIELD_BACKENDS}"
        )
    # Inductor/Triton is useful for the production CUDA float32 path. Preserve
    # the eager implementation for CPU and float64 parity tests.
    if backend == "compiled" and query.is_cuda and query.dtype == torch.float32:
        return _compiled_local_field(query, positions, radii, factor_a, beta)
    return evaluate_local_field(query, positions, radii, factor_a, beta)


def warmup_compiled_local_field(device, support_count=192):
    """Compile forward/no-grad and backward graphs before timed training."""
    if device.type != "cuda":
        return
    count = 96
    query = torch.randn(count, 3, device=device, dtype=torch.float32, requires_grad=True)
    positions = torch.randn(
        count, support_count, 3, device=device, dtype=torch.float32, requires_grad=True
    )
    radii = (0.5 + torch.rand(count, support_count, device=device)).requires_grad_(True)
    factor_a = torch.randn(
        count, support_count, device=device, dtype=torch.float32, requires_grad=True
    )
    beta = torch.randn(
        count, support_count, 3, device=device, dtype=torch.float32, requires_grad=True
    )
    with torch.no_grad():
        _compiled_local_field(query, positions, radii, factor_a, beta)
    value, gradient = _compiled_local_field(query, positions, radii, factor_a, beta)
    (value.mean() + gradient.square().mean()).backward()
    torch.cuda.synchronize(device)
