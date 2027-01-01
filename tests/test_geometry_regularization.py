"""Regression tests for the production geometry regularizer."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import torch

from utils.geometry_field import evaluate_local_field
from utils.geometry_regularization import (
    TangentCurvatureVariationLoss as ProductionLoss,
    build_geometry_regularizer,
    hrbf_l2_terms,
)


class FakePointCloud:
    def __init__(self, tensors):
        self.positions = tensors["positions"]
        self.radii = tensors["radii"]
        self.factor_a = tensors["factor_a"]
        self.factor_b = tensors["factor_b"]
        self.normals = tensors["normals"]

    def get_scale(self):
        return self.radii

    def get_factor_a(self):
        return self.factor_a

    def get_factor_b(self):
        return self.factor_b


def make_tensors():
    generator = torch.Generator().manual_seed(20260804)
    tensors = {
        "positions": 0.35 * torch.randn(12, 3, generator=generator),
        "radii": 0.55 + 0.10 * torch.rand(12, generator=generator),
        "factor_a": -0.45 + 0.08 * torch.randn(12, generator=generator),
        "factor_b": 0.7 + 0.1 * torch.rand(12, generator=generator),
        "normals": torch.randn(12, 3, generator=generator),
    }
    return {
        name: value.to(dtype=torch.float64).requires_grad_(True)
        for name, value in tensors.items()
    }


def prepare_loss(loss, pointcloud):
    roots = torch.tensor(
        [
            [-0.10, 0.05, 0.02],
            [0.08, -0.07, 0.03],
            [0.04, 0.02, -0.09],
            [-0.05, -0.03, 0.11],
        ],
        dtype=pointcloud.positions.dtype,
    )
    loss.roots = roots.clone()
    loss.support_indices = torch.arange(len(pointcloud.positions)).repeat(len(roots), 1)
    loss.positions_data_ptr = pointcloud.positions.data_ptr()
    loss.last_refresh_iteration = 3000
    return loss


class GeometryRegularizationParityTest(unittest.TestCase):
    def test_spatial_gradient_matches_autograd(self):
        query = torch.tensor([[0.1, 0.2, -0.3], [1.5, 0.0, 0.0]],
                             dtype=torch.float64, requires_grad=True)
        # Both supports overlap at the first query. Only the second reaches the next.
        positions = query.new_tensor([[0, 0, 0], [0.5, 0, 0]])
        radii = query.new_tensor([[0.4, 0.7]])
        a = query.new_tensor([[-1.2, 0.3]])
        beta = query.new_tensor([[1, 0, 0], [0, -0.5, 0.2]])
        field, gradient = evaluate_local_field(query, positions, radii, a, beta)
        expected, = torch.autograd.grad(field.sum(), query)
        torch.testing.assert_close(gradient, expected, atol=1e-12, rtol=1e-12)

    def test_hrbf_l2_sums_and_gradients(self):
        t = make_tensors()
        a, b = t["factor_a"], t["factor_b"]
        log_r = t["radii"].detach().log().requires_grad_()
        n = torch.nn.functional.normalize(t["normals"], dim=1).detach().requires_grad_()
        alpha2, beta2 = hrbf_l2_terms(a, b, log_r.exp(), n)
        torch.testing.assert_close(alpha2, a.square().sum() / (4 * torch.pi**2))
        torch.testing.assert_close(beta2, (b * t["radii"]).square().sum() / (4 * torch.pi**2))
        torch.autograd.gradcheck(
            lambda a, b, r, n: hrbf_l2_terms(a, b, r.exp(), n), (a, b, log_r, n)
        )

    def test_loss_and_gradients_are_finite_and_deterministic(self):
        kwargs = {
            "tangent_weight": 0.10,
            "fairness_weight": 0.005,
            "offset_scales": (0.75, 1.5),
            "fairness_scales": (1.5, 3.0),
            "fairness_scale": 0.10,
            "roots_per_iteration": 4,
            "auxiliary_roots": 4,
            "support_neighbors": 12,
            "start_iteration": 500,
            "warmup_iterations": 2500,
            "root_refresh_interval": 500,
            "diagnostic_interval": 10_000,
            "random_seed": 20261411,
            "auxiliary_seed": 20264012,
            "field_backend": "eager",
        }
        first_tensors = make_tensors()
        second_tensors = {
            name: value.detach().clone().requires_grad_(True)
            for name, value in first_tensors.items()
        }
        first_pc = FakePointCloud(first_tensors)
        second_pc = FakePointCloud(second_tensors)
        first = prepare_loss(ProductionLoss(**kwargs), first_pc)
        second = prepare_loss(ProductionLoss(**kwargs), second_pc)

        first_value = first(first_pc, 3001, {})
        second_value = second(second_pc, 3001, {})
        self.assertTrue(torch.isfinite(first_value))
        self.assertGreater(first_value.item(), 0.0)
        torch.testing.assert_close(first_value, second_value, rtol=0, atol=0)

        first_value.backward()
        second_value.backward()
        for name in first_tensors:
            with self.subTest(parameter=name):
                self.assertIsNotNone(first_tensors[name].grad)
                self.assertTrue(torch.isfinite(first_tensors[name].grad).all())
                torch.testing.assert_close(
                    first_tensors[name].grad,
                    second_tensors[name].grad,
                    rtol=0,
                    atol=0,
                )

    def test_factory_uses_approved_defaults(self):
        config = SimpleNamespace(
            training=SimpleNamespace(
                seed=20260711,
                geometry_regularization=SimpleNamespace(enabled=True),
            )
        )
        regularizer = build_geometry_regularizer(config)
        self.assertIsInstance(regularizer, ProductionLoss)
        self.assertEqual(regularizer.weight, 0.10)
        self.assertEqual(regularizer.fairness_weight, 0.005)
        self.assertEqual(regularizer.offset_scales, (0.75, 1.5))
        self.assertEqual(regularizer.fairness_scales, (1.5, 3.0))
        self.assertEqual(regularizer.start_iteration, 500)
        self.assertEqual(regularizer.warmup_iterations, 2500)
        self.assertEqual(regularizer.random_seed, 20261411)
        self.assertEqual(regularizer.auxiliary_seed, 20264012)
        self.assertEqual(regularizer.field_backend, "compiled")

    def test_cached_indices_are_remapped_after_reordering(self):
        tensors = make_tensors()
        pointcloud = FakePointCloud(tensors)
        regularizer = prepare_loss(ProductionLoss(field_backend="eager"), pointcloud)
        old_positions = pointcloud.positions.detach().clone()
        old_support_positions = old_positions[regularizer.support_indices]
        permutation = torch.tensor([3, 1, 8, 0, 5, 10, 2, 11, 6, 4, 9, 7])
        pointcloud.positions = pointcloud.positions[permutation]
        regularizer.on_pointcloud_reordered(permutation, pointcloud)
        remapped_support_positions = pointcloud.positions.detach()[regularizer.support_indices]
        torch.testing.assert_close(remapped_support_positions, old_support_positions)
        self.assertEqual(regularizer.positions_data_ptr, pointcloud.positions.data_ptr())

    def test_factory_is_disabled_when_block_is_missing(self):
        config = SimpleNamespace(training=SimpleNamespace())
        self.assertIsNone(build_geometry_regularizer(config))


if __name__ == "__main__":
    unittest.main()
