"""Tests for exact support selection used by zero-set root sampling."""

import torch

from utils.surface_roots import _ray_sphere_supports


def _reference_supports(origins, directions, positions, radii, znear):
    rows = []
    for origin, direction in zip(origins, directions):
        relative = positions - origin
        center_t = torch.sum(relative * direction, dim=1)
        perpendicular2 = torch.clamp(
            torch.sum(relative * relative, dim=1) - center_t * center_t, min=0.0
        )
        support2 = 9.0 * radii**2
        half = torch.sqrt(torch.clamp(support2 - perpendicular2, min=0.0))
        rows.append(
            torch.nonzero(
                (perpendicular2 <= support2) & (center_t + half > znear),
                as_tuple=False,
            ).flatten()
        )
    return rows


def test_batched_support_scan_matches_direct_reference():
    generator = torch.Generator().manual_seed(20260804)
    origins = torch.randn(19, 3, generator=generator)
    directions = torch.nn.functional.normalize(
        torch.randn(19, 3, generator=generator), dim=1
    )
    positions = 3.0 * torch.randn(137, 3, generator=generator)
    radii = 0.05 + 0.8 * torch.rand(137, generator=generator)
    expected = _reference_supports(origins, directions, positions, radii, 0.1)
    actual = _ray_sphere_supports(
        origins, directions, positions, radii, 0.1,
        support_scan_chunk=17, scan_ray_batch=5,
    )
    assert len(actual) == len(expected)
    for actual_row, expected_row in zip(actual, expected):
        torch.testing.assert_close(actual_row, expected_row, rtol=0, atol=0)
