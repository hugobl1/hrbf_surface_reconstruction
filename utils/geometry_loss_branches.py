"""Pure full-branch geometry losses suitable for whole-graph compilation."""

from __future__ import annotations

import torch

from utils.geometry_field import evaluate_local_field


def evaluate_grouped_local_field(query, positions, radii, factor_a, beta):
    delta = query[:, :, None, :] - positions[None, :, :, :]
    dist2 = torch.sum(delta * delta, dim=3)
    r2 = radii * radii
    active = dist2 <= 9.0 * r2[None, :, :]
    weight = torch.exp(-dist2 / (2.0 * r2[None, :, :])) / (2.0 * torch.pi)
    h = factor_a[None, :, :] + torch.sum(
        delta * beta[None, :, :, :], dim=3
    ) / radii[None, :, :]
    value = 0.5 + torch.where(
        active, weight * h, torch.zeros_like(weight)
    ).sum(dim=2)
    terms = weight[:, :, :, None] * (
        beta[None, :, :, :] / radii[None, :, :, None]
        - h[:, :, :, None] * delta / r2[None, :, :, None]
    )
    gradient = torch.where(
        active[:, :, :, None], terms, torch.zeros_like(terms)
    ).sum(dim=2)
    return value, gradient


def _frame(normal):
    axis = torch.argmin(torch.abs(normal), dim=1)
    reference = torch.nn.functional.one_hot(axis, num_classes=3).to(normal.dtype)
    tangent_1 = torch.nn.functional.normalize(torch.cross(normal, reference, dim=1), dim=1)
    tangent_2 = torch.nn.functional.normalize(torch.cross(normal, tangent_1, dim=1), dim=1)
    return tangent_1, tangent_2


def _project_single(query, positions, radii, factor_a, beta, local_radius, steps):
    projected = query.detach()
    for _ in range(steps):
        f, grad = evaluate_local_field(
            projected, positions.detach(), radii.detach(), factor_a.detach(), beta.detach()
        )
        grad2 = torch.sum(grad * grad, dim=1).clamp_min(1e-8)
        update = f[:, None] * grad / grad2[:, None]
        limit = 0.5 * local_radius
        scale = torch.clamp(
            limit / torch.linalg.norm(update, dim=1).clamp_min(1e-8), max=1.0
        )
        projected = projected - update * scale[:, None]
    return projected.detach()


def _project_grouped(query, positions, radii, factor_a, beta, local_radius, steps):
    projected = query.detach()
    for _ in range(steps):
        f, grad = evaluate_grouped_local_field(
            projected, positions.detach(), radii.detach(), factor_a.detach(), beta.detach()
        )
        grad2 = torch.sum(grad * grad, dim=2).clamp_min(1e-8)
        update = f[:, :, None] * grad / grad2[:, :, None]
        limit = 0.5 * local_radius[None, :]
        scale = torch.clamp(
            limit / torch.linalg.norm(update, dim=2).clamp_min(1e-8), max=1.0
        )
        projected = projected - update * scale[:, :, None]
    return projected.detach()


def tangent_branch(
    query, positions, radii, factor_a, beta, offset_scales, robust_scale
):
    local_radius = torch.median(radii.detach(), dim=1).values.clamp_min(1e-8)
    query = _project_single(
        query, positions, radii, factor_a, beta, local_radius, steps=1
    )
    f_center, grad_center = evaluate_local_field(
        query, positions, radii, factor_a, beta
    )
    normal_center = torch.nn.functional.normalize(grad_center, dim=1)
    tangent_1, tangent_2 = _frame(normal_center.detach())
    directions = torch.stack((tangent_1, -tangent_1, tangent_2, -tangent_2), dim=0)
    offsets = query[None, None, :, :] + (
        offset_scales[:, None, None, None]
        * local_radius[None, None, :, None]
        * directions[None, :, :, :]
    )
    offsets = offsets.reshape(-1, len(query), 3)
    projected = _project_grouped(
        offsets, positions, radii, factor_a, beta, local_radius, steps=2
    )
    f_offset, grad_offset = evaluate_grouped_local_field(
        projected, positions, radii, factor_a, beta
    )
    normal_offset = torch.nn.functional.normalize(grad_offset, dim=2)
    dot = torch.sum(normal_offset * normal_center[None, :, :], dim=2).clamp(-1.0, 1.0)
    discrepancy = 1.0 - dot
    robust = robust_scale * discrepancy / (robust_scale + discrepancy)
    return robust.mean(), query, f_center, f_offset, dot


def _bounded_square(value, scale):
    z = (value / scale) ** 2
    return z / (1.0 + z)


def curvature_branch(
    query, positions, radii, factor_a, beta, fairness_scales, fairness_scale
):
    local_radius = torch.median(radii.detach(), dim=1).values.clamp_min(1e-8)
    query = _project_single(
        query, positions, radii, factor_a, beta, local_radius, steps=1
    )
    f_center, grad_center = evaluate_local_field(
        query, positions, radii, factor_a, beta
    )
    normal_center = torch.nn.functional.normalize(grad_center, dim=1)
    tangent_1, tangent_2 = _frame(normal_center.detach())
    directions = torch.stack((tangent_1, tangent_2), dim=0)
    displacement = (
        fairness_scales[:, None, None, None]
        * local_radius[None, None, :, None]
        * directions[None, :, :, :]
    ).reshape(-1, len(query), 3)
    plus = query[None, :, :] + displacement
    minus = query[None, :, :] - displacement
    endpoints = _project_grouped(
        torch.cat((plus, minus), dim=0),
        positions, radii, factor_a, beta, local_radius, steps=2,
    )
    _, gradients = evaluate_grouped_local_field(
        endpoints, positions, radii, factor_a, beta
    )
    normals = torch.nn.functional.normalize(gradients, dim=2)
    group_count = len(fairness_scales) * 2
    plus_normals, minus_normals = normals[:group_count], normals[group_count:]
    scales = fairness_scales[:, None].expand(-1, 2).reshape(-1, 1, 1)
    derivative_plus = (plus_normals - normal_center[None, :, :]) / scales
    derivative_minus = (normal_center[None, :, :] - minus_normals) / scales
    difference = derivative_plus - derivative_minus
    difference = difference - torch.sum(
        difference * normal_center[None, :, :], dim=2, keepdim=True
    ) * normal_center[None, :, :]
    variation = torch.linalg.norm(difference, dim=2)
    return _bounded_square(variation, fairness_scale).mean(), query, f_center, variation


compiled_tangent_branch = torch.compile(tangent_branch, dynamic=True, fullgraph=True)
compiled_curvature_branch = torch.compile(curvature_branch, dynamic=True, fullgraph=True)
