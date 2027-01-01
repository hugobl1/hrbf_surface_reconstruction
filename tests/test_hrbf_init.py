from pathlib import Path

import numpy as np
import pytest

from utils.config_validation import ConfigValidationError, apply_overrides, load_config, validate_config
from utils.hrbf_init import closed_form_factors

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_local_hrbf_matches_dense_solution():
    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("PointCloud requires the simple_knn CUDA extension")
    from classes.point_cloud import hrbf_solve_gaussian_scalar_beta

    points = np.array([[0, 0, 0], [0.4, 0.1, 0], [0, 0.3, 0.2]])
    normals = np.array([[1, 0, 0], [1, 0, 0], [0, -1, 0]])
    radii = np.array([0.4, 0.6, 0.5])
    reg = 1e-4
    a, b = hrbf_solve_gaussian_scalar_beta(points, normals, radii, regularization=reg)

    # One value and three spatial derivatives per point, using all three centers.
    rows = []
    for point in points:
        delta = point - points
        weight = np.exp(-0.5 * (delta**2).sum(axis=1) / radii**2) / (2 * np.pi)
        h = (delta * normals).sum(axis=1) / radii
        grad = -delta.T * weight / radii**2
        rows.append(np.r_[weight, weight * h])
        rows.extend(np.c_[grad, grad * h + normals.T * weight / radii])

    system = np.vstack([rows, np.sqrt(reg) * np.eye(6)])
    target = np.r_[np.c_[np.full(3, -0.5), normals].ravel(), np.zeros(6)]
    expected = np.linalg.lstsq(system, target, rcond=None)[0]
    assert expected[-1] < 0  # Exercise the post-solve clamp.
    np.testing.assert_allclose(a, expected[:3], rtol=1e-5)
    np.testing.assert_allclose(b, expected[3:].clip(min=0), rtol=1e-5)


@pytest.mark.parametrize("eta", [0.0, 0.0001, 0.5, 2.0])
def test_closed_form_matches_diagonal_hermite_system(eta):
    radii = np.geomspace(1e-4, 10.0, 128)
    normal = np.array([0.6, 0.0, 0.8])
    a, b = closed_form_factors(radii, eta)
    for r, bi in zip(radii, b):
        # Paper Eqs. 14–15, Gaussian Hessian at the center is -I/R².
        block = np.diag([1.0, 1 / r**2, 1 / r**2, 1 / r**2])
        expected = np.linalg.solve(block + eta * np.eye(4), np.r_[-0.5, normal])
        actual = np.r_[a, r * bi * normal] / (2 * np.pi)
        np.testing.assert_allclose(actual, expected, rtol=1e-12)


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yml")), ids=lambda p: p.stem)
def test_closed_form_override_preserves_defaults(path):
    cfg = load_config(path)
    original = "random" if path.stem.startswith("nerf_synthetic") else "local_hrbf"
    assert cfg.pointcloud.ply.init_solver == original
    apply_overrides(
        cfg,
        ["pointcloud.ply.init_solver", "pointcloud.ply.closed_form_eta"],
        ["closed_form", "0"],
    )
    validate_config(cfg)
    assert cfg.pointcloud.ply.closed_form_eta == 0


@pytest.mark.parametrize("eta", [-1, True, None, float("inf"), float("nan")])
def test_invalid_eta_rejected_before_training(eta):
    cfg = load_config(CONFIGS / "dtu.yml")
    cfg.pointcloud.ply.init_solver = "closed_form"
    cfg.pointcloud.ply.closed_form_eta = eta
    with pytest.raises(ConfigValidationError, match="closed_form_eta"):
        validate_config(cfg)
    with pytest.raises(ValueError, match="closed_form_eta"):
        closed_form_factors(np.ones(1), eta)
