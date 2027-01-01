"""Maintained same-sheet tangent and curvature-variation regularizers.

This implementation intentionally matches the selected experimental reference.
Offsets are projected onto the local zero set before normals are compared.
"""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from scipy.spatial import cKDTree

from utils import surface_roots
from utils.geometry_field import (
    SUPPORTED_FIELD_BACKENDS,
    evaluate_local_field_with_backend,
    warmup_compiled_local_field,
)
from utils.geometry_loss_branches import (
    compiled_curvature_branch,
    compiled_tangent_branch,
)


def hrbf_l2_terms(factor_a, factor_b, radii, normals):
    """Unweighted sums in Eq. 18, using the renderer's Gaussian convention."""
    alpha = factor_a / (2 * math.pi)
    beta = (radii * factor_b / (2 * math.pi))[:, None] * normals
    return alpha.square().sum(), beta.square().sum()


class TangentNormalConsistencyLoss:
    def __init__(
        self,
        weight=0.10,
        max_cached_roots=512,
        roots_per_iteration=128,
        support_neighbors=192,
        offset_scales=(0.75, 1.5),
        robust_angle_degrees=20.0,
        start_iteration=500,
        warmup_iterations=2500,
        root_refresh_interval=500,
        diagnostic_interval=50,
        random_seed=20260711 + 700,
        field_backend="compiled",
        root_backend="analytic",
        branch_backend="eager",
        root_views_per_refresh=1,
        root_rays_per_view=1024,
    ):
        self.weight = float(weight)
        self.max_cached_roots = int(max_cached_roots)
        self.roots_per_iteration = int(roots_per_iteration)
        self.support_neighbors = int(support_neighbors)
        self.offset_scales = tuple(float(value) for value in offset_scales)
        self.robust_scale = 1.0 - math.cos(math.radians(float(robust_angle_degrees)))
        self.start_iteration = int(start_iteration)
        self.warmup_iterations = int(warmup_iterations)
        self.root_refresh_interval = int(root_refresh_interval)
        self.diagnostic_interval = int(diagnostic_interval)
        self.random_seed = int(random_seed)
        self.field_backend = str(field_backend)
        self.root_backend = str(root_backend)
        self.branch_backend = str(branch_backend)
        self.root_views_per_refresh = int(root_views_per_refresh)
        self.root_rays_per_view = int(root_rays_per_view)
        if self.branch_backend not in {"eager", "compiled"}:
            raise ValueError("branch_backend must be 'eager' or 'compiled'")
        if self.field_backend not in SUPPORTED_FIELD_BACKENDS:
            raise ValueError(
                f"Unsupported geometry field backend {self.field_backend!r}; "
                f"expected one of {SUPPORTED_FIELD_BACKENDS}"
            )
        self.refresh_count = 0
        self.last_refresh_iteration = -1
        self.positions_data_ptr = None
        self.roots = None
        self.support_indices = None
        self.generator = None
        self.diagnostics = []
        self.optix_root_finder = None

    def _ramp(self, iteration):
        if iteration < self.start_iteration:
            return 0.0
        return min(1.0, (iteration - self.start_iteration + 1) / max(self.warmup_iterations, 1))

    def _needs_refresh(self, pointcloud, iteration):
        return (
            self.roots is None
            or self.positions_data_ptr != pointcloud.positions.data_ptr()
            or iteration - self.last_refresh_iteration >= self.root_refresh_interval
        )

    def _evaluate_field(self, query, positions, radii, factor_a, beta):
        return evaluate_local_field_with_backend(
            query,
            positions,
            radii,
            factor_a,
            beta,
            backend=self.field_backend,
        )

    def warmup(self, pointcloud):
        if self.field_backend == "compiled":
            warmup_compiled_local_field(
                pointcloud.positions.device,
                support_count=min(self.support_neighbors, len(pointcloud.positions)),
            )

    def on_pointcloud_reordered(self, reordering_index, pointcloud):
        """Remap cached old indices after new = old[reordering_index]."""
        if self.support_indices is not None:
            inverse = torch.empty_like(reordering_index)
            inverse[reordering_index] = torch.arange(
                len(reordering_index), device=reordering_index.device
            )
            self.support_indices = inverse[self.support_indices]
        self.positions_data_ptr = pointcloud.positions.data_ptr()

    @torch.no_grad()
    def _refresh(self, pointcloud, iteration, context):
        device = pointcloud.positions.device
        cameras = list(context.get("cameras") or [context["camera"]])
        current_camera = context["camera"]
        extra_cameras = [camera for camera in cameras if camera is not current_camera]
        view_count = min(self.root_views_per_refresh, len(cameras))
        selected_cameras = [current_camera]
        if view_count > 1 and extra_cameras:
            order = torch.randperm(
                len(extra_cameras),
                generator=torch.Generator().manual_seed(
                    self.random_seed + 100_000 + self.refresh_count
                ),
            ).tolist()
            selected_cameras.extend(extra_cameras[index] for index in order[: view_count - 1])
        roots_per_view = math.ceil(self.max_cached_roots / len(selected_cameras))
        cfg = SimpleNamespace(
            n_rays=self.root_rays_per_view,
            max_candidates=roots_per_view,
            opacity_threshold=0.5,
            ray_selection="random",
            root_coarse_samples=512,
            root_bisection_steps=20,
            root_ray_batch_size=8,
            root_support_scan_chunk=16384,
            root_residual_tolerance=1e-3,
            root_backend=self.root_backend,
        )
        if self.root_backend in {"compare_optix", "optix"}:
            if self.optix_root_finder is None:
                from utils.optix_root_finder import OptixSlabRootFinder
                self.optix_root_finder = OptixSlabRootFinder(context["optix_context"])
            cfg.optix_root_finder = self.optix_root_finder
            cfg.optix_context = context
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        with torch.random.fork_rng(devices=[device_index]):
            seed = self.random_seed + self.refresh_count
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            roots_by_view = []
            counts_by_view = []
            for camera_index, camera in enumerate(selected_cameras):
                roots_view = surface_roots.propose_verified_first_zero(
                    pointcloud,
                    camera,
                    cfg,
                    context["ray_transmittance"] if camera_index == 0 else None,
                    context["hit_prim_idx"],
                    context["max_prim_slice"],
                    supersampling=context["supersampling"],
                ).detach()
                roots_by_view.append(roots_view)
                counts_by_view.append(int(len(roots_view)))
            roots = torch.cat(roots_by_view, dim=0)
            if len(roots) > self.max_cached_roots:
                keep = torch.randperm(len(roots), device=device)[: self.max_cached_roots]
                roots = roots[keep]
        self.refresh_count += 1
        self.last_refresh_iteration = int(iteration)
        self.positions_data_ptr = pointcloud.positions.data_ptr()
        self.roots = roots
        if not len(roots):
            self.support_indices = None
            return

        tree = cKDTree(pointcloud.positions.detach().float().cpu().numpy())
        k = min(self.support_neighbors, len(pointcloud.positions))
        _, indices = tree.query(roots.float().cpu().numpy(), k=k, workers=-1)
        if indices.ndim == 1:
            indices = indices[:, None]
        self.support_indices = torch.as_tensor(indices, dtype=torch.long, device=device)
        print("TANGENT_NORMAL_ROOT_REFRESH", json.dumps({
            "iteration": int(iteration), "roots": int(len(roots)), "support_k": int(k),
            "views": int(len(selected_cameras)), "rays_per_view": self.root_rays_per_view,
            "roots_by_view": counts_by_view,
        }, sort_keys=True))

    @staticmethod
    def _tangent_frame(normal):
        # Pick the coordinate axis least aligned with n for numerical stability.
        axis_index = torch.argmin(torch.abs(normal), dim=1)
        reference = torch.nn.functional.one_hot(axis_index, num_classes=3).to(normal.dtype)
        tangent_1 = torch.nn.functional.normalize(torch.cross(normal, reference, dim=1), dim=1)
        tangent_2 = torch.nn.functional.normalize(torch.cross(normal, tangent_1, dim=1), dim=1)
        return tangent_1, tangent_2

    def __call__(self, pointcloud, iteration, render_context=None):
        ramp = self._ramp(iteration)
        if ramp == 0.0:
            return pointcloud.positions.new_zeros(())
        if render_context is None:
            raise RuntimeError("TangentNormalConsistencyLoss requires render context")
        if self._needs_refresh(pointcloud, iteration):
            self._refresh(pointcloud, iteration, render_context)
        if self.support_indices is None or not len(self.roots):
            return pointcloud.positions.new_zeros(())

        device = pointcloud.positions.device
        if self.generator is None:
            self.generator = torch.Generator(device=device)
            self.generator.manual_seed(self.random_seed + 1)
        count = min(self.roots_per_iteration, len(self.roots))
        selected = torch.randperm(len(self.roots), device=device, generator=self.generator)[:count]
        query = self.roots[selected].to(dtype=pointcloud.positions.dtype)
        idx = self.support_indices[selected]
        positions = pointcloud.positions[idx]
        radii = pointcloud.get_scale()[idx].reshape(idx.shape).clamp_min(1e-8)
        factor_a = pointcloud.get_factor_a()[idx].reshape(idx.shape)
        normals = torch.nn.functional.normalize(pointcloud.normals[idx], dim=2)
        beta = pointcloud.get_factor_b()[idx].reshape(idx.shape)[:, :, None] * normals

        if self.branch_backend == "compiled":
            raw_loss, query, f_center, f_offset, dot = compiled_tangent_branch(
                query,
                positions,
                radii,
                factor_a,
                beta,
                query.new_tensor(self.offset_scales),
                query.new_tensor(self.robust_scale),
            )
            self.roots[selected] = query
            total = ramp * self.weight * raw_loss
            if iteration % self.diagnostic_interval == 0:
                angle = torch.rad2deg(torch.acos(dot.detach().reshape(-1)))
                row = {
                    "iteration": int(iteration), "ramp": float(ramp), "roots": int(count),
                    "samples": int(dot.numel()), "center_abs_f_mean": float(f_center.detach().abs().mean()),
                    "offset_abs_f_mean": float(f_offset.detach().abs().mean()),
                    "normal_angle_mean_degrees": float(angle.mean()),
                    "normal_angle_p90_degrees": float(torch.quantile(angle, 0.9)),
                    "raw_loss": float(raw_loss.detach()), "weighted_total": float(total.detach()),
                }
                self.diagnostics.append(row)
                print("TANGENT_NORMAL_DIAGNOSTIC", json.dumps(row, sort_keys=True))
            return total

        # Track the evolving zero set without differentiating through Newton.
        with torch.no_grad():
            f0, g0 = self._evaluate_field(
                query, positions.detach(), radii.detach(), factor_a.detach(), beta.detach()
            )
            g2 = torch.sum(g0 * g0, dim=1).clamp_min(1e-8)
            step = f0[:, None] * g0 / g2[:, None]
            max_step = 0.5 * torch.median(radii.detach(), dim=1).values
            scale = torch.clamp(max_step / torch.linalg.norm(step, dim=1).clamp_min(1e-8), max=1.0)
            query = (query - step * scale[:, None]).detach()
            self.roots[selected] = query

        f_center, grad_center = self._evaluate_field(query, positions, radii, factor_a, beta)
        normal_center = torch.nn.functional.normalize(grad_center, dim=1)
        tangent_1, tangent_2 = self._tangent_frame(normal_center.detach())
        local_radius = torch.median(radii.detach(), dim=1).values

        offset_queries = []
        scale_ids = []
        for scale_id, offset_scale in enumerate(self.offset_scales):
            distance = local_radius * offset_scale
            for tangent in (tangent_1, -tangent_1, tangent_2, -tangent_2):
                offset_queries.append(query + distance[:, None] * tangent)
                scale_ids.extend([scale_id] * count)
        offsets = torch.cat(offset_queries, dim=0)
        repeat = len(offset_queries)
        p_rep = positions.repeat(repeat, 1, 1)
        r_rep = radii.repeat(repeat, 1)
        a_rep = factor_a.repeat(repeat, 1)
        beta_rep = beta.repeat(repeat, 1, 1)

        # Two detached Newton steps keep each offset on the same local sheet.
        with torch.no_grad():
            projected = offsets.detach()
            for _ in range(2):
                f_off, g_off = self._evaluate_field(
                    projected, p_rep.detach(), r_rep.detach(), a_rep.detach(), beta_rep.detach()
                )
                g2 = torch.sum(g_off * g_off, dim=1).clamp_min(1e-8)
                newton = f_off[:, None] * g_off / g2[:, None]
                max_step = 0.5 * local_radius.repeat(repeat)
                step_scale = torch.clamp(
                    max_step / torch.linalg.norm(newton, dim=1).clamp_min(1e-8), max=1.0
                )
                projected = projected - newton * step_scale[:, None]

        f_offset, grad_offset = self._evaluate_field(projected, p_rep, r_rep, a_rep, beta_rep)
        normal_offset = torch.nn.functional.normalize(grad_offset, dim=1)
        center_rep = normal_center.repeat(repeat, 1)
        dot = torch.sum(center_rep * normal_offset, dim=1).clamp(-1.0, 1.0)
        discrepancy = 1.0 - dot
        robust = self.robust_scale * discrepancy / (self.robust_scale + discrepancy)
        raw_loss = robust.mean()
        total = ramp * self.weight * raw_loss

        if iteration % self.diagnostic_interval == 0:
            angle = torch.rad2deg(torch.acos(dot.detach()))
            row = {
                "iteration": int(iteration), "ramp": float(ramp), "roots": int(count),
                "samples": int(len(dot)), "center_abs_f_mean": float(f_center.detach().abs().mean()),
                "offset_abs_f_mean": float(f_offset.detach().abs().mean()),
                "normal_angle_mean_degrees": float(angle.mean()),
                "normal_angle_p90_degrees": float(torch.quantile(angle, 0.9)),
                "raw_loss": float(raw_loss.detach()), "weighted_total": float(total.detach()),
            }
            self.diagnostics.append(row)
            print("TANGENT_NORMAL_DIAGNOSTIC", json.dumps(row, sort_keys=True))
        return total

    def save_diagnostics(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "parameters": {
                "weight": self.weight,
                "max_cached_roots": self.max_cached_roots,
                "roots_per_iteration": self.roots_per_iteration,
                "support_neighbors": self.support_neighbors,
                "offset_scales": self.offset_scales,
                "robust_scale_1_minus_cos": self.robust_scale,
                "start_iteration": self.start_iteration,
                "warmup_iterations": self.warmup_iterations,
                "root_refresh_interval": self.root_refresh_interval,
                "random_seed": self.random_seed,
                "field_backend": self.field_backend,
                "root_backend": self.root_backend,
                "branch_backend": self.branch_backend,
            },
            "rows": self.diagnostics,
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

def _bounded_square(value, scale):
    z = (value / scale) ** 2
    return z / (1.0 + z)


class _TangentExtensionBase(TangentNormalConsistencyLoss):
    """Shared sampling and local projection helpers for auxiliary priors."""

    def __init__(self, *args, auxiliary_seed=20260712 + 2100, **kwargs):
        super().__init__(*args, **kwargs)
        self.auxiliary_seed = int(auxiliary_seed)
        self.auxiliary_generator = None
        self.auxiliary_diagnostics = []

    def _select_local_batch(self, pointcloud, count):
        device = pointcloud.positions.device
        if self.auxiliary_generator is None:
            self.auxiliary_generator = torch.Generator(device=device)
            self.auxiliary_generator.manual_seed(self.auxiliary_seed)
        count = min(int(count), len(self.roots))
        selected = torch.randperm(
            len(self.roots), device=device, generator=self.auxiliary_generator
        )[:count]
        query = self.roots[selected].to(dtype=pointcloud.positions.dtype)
        idx = self.support_indices[selected]
        positions = pointcloud.positions[idx]
        radii = pointcloud.get_scale()[idx].reshape(idx.shape).clamp_min(1e-8)
        factor_a = pointcloud.get_factor_a()[idx].reshape(idx.shape)
        normals = torch.nn.functional.normalize(pointcloud.normals[idx], dim=2)
        beta = pointcloud.get_factor_b()[idx].reshape(idx.shape)[:, :, None] * normals
        local_radius = torch.median(radii.detach(), dim=1).values.clamp_min(1e-8)
        return selected, query, positions, radii, factor_a, beta, local_radius

    def _project(self, query, positions, radii, factor_a, beta, local_radius, steps=2):
        with torch.no_grad():
            projected = query.detach()
            for _ in range(int(steps)):
                f, grad = self._evaluate_field(
                    projected,
                    positions.detach(),
                    radii.detach(),
                    factor_a.detach(),
                    beta.detach(),
                )
                grad2 = torch.sum(grad * grad, dim=1).clamp_min(1e-8)
                newton = f[:, None] * grad / grad2[:, None]
                max_step = 0.5 * local_radius
                step_scale = torch.clamp(
                    max_step / torch.linalg.norm(newton, dim=1).clamp_min(1e-8),
                    max=1.0,
                )
                projected = projected - newton * step_scale[:, None]
        return projected

    def _update_selected_roots(
        self, selected, query, positions, radii, factor_a, beta, local_radius
    ):
        projected = self._project(
            query, positions, radii, factor_a, beta, local_radius, steps=1
        )
        self.roots[selected] = projected
        return projected

    def _save_extension(self, path, name, parameters):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "name": name,
                    "parameters": parameters,
                    "tangent_parameters": {
                        "weight": self.weight,
                        "offset_scales": self.offset_scales,
                        "roots_per_iteration": self.roots_per_iteration,
                        "support_neighbors": self.support_neighbors,
                        "start_iteration": self.start_iteration,
                        "warmup_iterations": self.warmup_iterations,
                        "root_refresh_interval": self.root_refresh_interval,
                    },
                    "tangent_rows": self.diagnostics,
                    "auxiliary_rows": self.auxiliary_diagnostics,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )


class TangentCurvatureVariationLoss(_TangentExtensionBase):
    """Classic tangent loss plus variation-of-curvature surface fairness."""

    def __init__(
        self,
        tangent_weight=0.10,
        fairness_weight=0.005,
        fairness_scales=(1.5, 3.0),
        fairness_scale=0.10,
        auxiliary_roots=96,
        random_seed=20260712 + 2300,
        **kwargs,
    ):
        super().__init__(weight=tangent_weight, random_seed=random_seed, **kwargs)
        self.fairness_weight = float(fairness_weight)
        self.fairness_scales = tuple(float(value) for value in fairness_scales)
        self.fairness_scale = float(fairness_scale)
        self.auxiliary_roots = int(auxiliary_roots)

    def __call__(self, pointcloud, iteration, render_context=None):
        tangent_total = super().__call__(pointcloud, iteration, render_context)
        ramp = self._ramp(iteration)
        if ramp == 0.0 or self.support_indices is None or not len(self.roots):
            return tangent_total
        if self.fairness_weight == 0.0:
            return tangent_total

        selected, query, positions, radii, factor_a, beta, local_radius = (
            self._select_local_batch(pointcloud, self.auxiliary_roots)
        )
        if self.branch_backend == "compiled":
            raw_loss, query, f_center, variation = compiled_curvature_branch(
                query,
                positions,
                radii,
                factor_a,
                beta,
                query.new_tensor(self.fairness_scales),
                query.new_tensor(self.fairness_scale),
            )
            self.roots[selected] = query
            fairness_total = ramp * self.fairness_weight * raw_loss
            total = tangent_total + fairness_total
            if iteration % self.diagnostic_interval == 0:
                group_count = len(self.fairness_scales) * 2
                variation_grouped = variation.reshape(group_count, len(query))
                row = {
                    "iteration": int(iteration), "ramp": float(ramp), "roots": int(len(query)),
                    "center_abs_f_mean": float(f_center.detach().abs().mean()),
                    "variation_mean": float(variation.detach().mean()),
                    "variation_p90": float(torch.quantile(variation.detach(), 0.9)),
                    "per_scale_mean": {
                        str(scale): float(variation_grouped[2*i:2*i+2].mean())
                        for i, scale in enumerate(self.fairness_scales)
                    },
                    "raw_loss": float(raw_loss.detach()),
                    "weighted_total": float(fairness_total.detach()),
                }
                self.auxiliary_diagnostics.append(row)
                print("CURVATURE_VARIATION_DIAGNOSTIC", json.dumps(row, sort_keys=True))
            return total
        query = self._update_selected_roots(
            selected, query, positions, radii, factor_a, beta, local_radius
        )
        f_center, grad_center = self._evaluate_field(
            query, positions, radii, factor_a, beta
        )
        normal_center = torch.nn.functional.normalize(grad_center, dim=1)
        tangent_1, tangent_2 = self._tangent_frame(normal_center.detach())
        groups = [
            (float(scale), tangent)
            for scale in self.fairness_scales
            for tangent in (tangent_1, tangent_2)
        ]
        group_count = len(groups)
        plus_queries = []
        minus_queries = []
        for scale, tangent in groups:
            h = scale * local_radius
            plus_queries.append(query + h[:, None] * tangent)
            minus_queries.append(query - h[:, None] * tangent)

        # Project every scale/direction/sign combination together. Each point
        # remains independent; batching only removes repeated kernel launches.
        endpoint_queries = torch.cat(plus_queries + minus_queries, dim=0)
        repeat = 2 * group_count
        positions_rep = positions.repeat(repeat, 1, 1)
        radii_rep = radii.repeat(repeat, 1)
        factor_a_rep = factor_a.repeat(repeat, 1)
        beta_rep = beta.repeat(repeat, 1, 1)
        local_radius_rep = local_radius.repeat(repeat)
        endpoints = self._project(
            endpoint_queries,
            positions_rep,
            radii_rep,
            factor_a_rep,
            beta_rep,
            local_radius_rep,
            steps=2,
        )
        _, endpoint_gradients = self._evaluate_field(
            endpoints, positions_rep, radii_rep, factor_a_rep, beta_rep
        )
        endpoint_normals = torch.nn.functional.normalize(endpoint_gradients, dim=1)
        batch_size = len(query)
        plus_normals = endpoint_normals[: group_count * batch_size].reshape(
            group_count, batch_size, 3
        )
        minus_normals = endpoint_normals[group_count * batch_size :].reshape(
            group_count, batch_size, 3
        )

        measures = []
        detached_by_scale = {str(scale): [] for scale in self.fairness_scales}
        for group_index, (scale, _tangent) in enumerate(groups):
            derivative_plus = (plus_normals[group_index] - normal_center) / scale
            derivative_minus = (normal_center - minus_normals[group_index]) / scale
            difference = derivative_plus - derivative_minus
            # Remove the normal component caused by rotating a unit normal;
            # retain the tangent component associated with curvature change.
            difference = difference - torch.sum(
                difference * normal_center, dim=1, keepdim=True
            ) * normal_center
            magnitude = torch.linalg.norm(difference, dim=1)
            measures.append(magnitude)
            detached_by_scale[str(scale)].append(magnitude.detach())
        per_scale = {
            key: torch.cat(scale_measures)
            for key, scale_measures in detached_by_scale.items()
        }

        variation = torch.cat(measures)
        raw_loss = _bounded_square(variation, self.fairness_scale).mean()
        fairness_total = ramp * self.fairness_weight * raw_loss
        total = tangent_total + fairness_total
        if iteration % self.diagnostic_interval == 0:
            row = {
                "iteration": int(iteration),
                "ramp": float(ramp),
                "roots": int(len(query)),
                "center_abs_f_mean": float(f_center.detach().abs().mean()),
                "variation_mean": float(variation.detach().mean()),
                "variation_p90": float(torch.quantile(variation.detach(), 0.9)),
                "per_scale_mean": {
                    key: float(value.mean()) for key, value in per_scale.items()
                },
                "raw_loss": float(raw_loss.detach()),
                "weighted_total": float(fairness_total.detach()),
            }
            self.auxiliary_diagnostics.append(row)
            print("CURVATURE_VARIATION_DIAGNOSTIC", json.dumps(row, sort_keys=True))
        return total

    def save_diagnostics(self, path):
        self._save_extension(
            path,
            "tangent_curvature_variation",
            {
                "fairness_weight": self.fairness_weight,
                "fairness_scales": self.fairness_scales,
                "fairness_scale": self.fairness_scale,
                "auxiliary_roots": self.auxiliary_roots,
            },
        )


SUPPORTED_GEOMETRY_REGULARIZER = "tangent_curvature_variation"


def build_geometry_regularizer(config):
    """Build the configured production geometry regularizer.

    The block lives at training.geometry_regularization. Missing or disabled
    configuration preserves the historical training behavior.
    """
    cfg = getattr(config.training, "geometry_regularization", None)
    if cfg is None or not bool(getattr(cfg, "enabled", False)):
        return None

    name = str(getattr(cfg, "name", SUPPORTED_GEOMETRY_REGULARIZER))
    if name != SUPPORTED_GEOMETRY_REGULARIZER:
        raise ValueError(
            f"Unsupported geometry regularizer {name!r}; expected "
            f"{SUPPORTED_GEOMETRY_REGULARIZER!r}"
        )

    seed = int(getattr(config.training, "seed", 20260711))
    tangent_weight = float(getattr(cfg, "tangent_weight", 0.10))
    fairness_weight = float(getattr(cfg, "curvature_variation_weight", 0.005))
    offset_scales = tuple(float(value) for value in getattr(cfg, "tangent_offset_scales", (0.75, 1.5)))
    fairness_scales = tuple(float(value) for value in getattr(cfg, "curvature_variation_scales", (1.5, 3.0)))

    if tangent_weight < 0 or fairness_weight < 0 or tangent_weight + fairness_weight == 0:
        raise ValueError("Geometry regularization weights must be non-negative and not both zero")
    positive_values = {
        "fairness_scale": float(getattr(cfg, "fairness_scale", 0.10)),
        "max_cached_roots": int(getattr(cfg, "max_cached_roots", 512)),
        "roots_per_iteration": int(getattr(cfg, "roots_per_iteration", 128)),
        "auxiliary_roots": int(getattr(cfg, "auxiliary_roots", 96)),
        "support_neighbors": int(getattr(cfg, "support_neighbors", 192)),
        "root_refresh_interval": int(getattr(cfg, "root_refresh_interval", 500)),
        "diagnostic_interval": int(getattr(cfg, "diagnostic_interval", 50)),
        "root_views_per_refresh": int(getattr(cfg, "root_views_per_refresh", 1)),
        "root_rays_per_view": int(getattr(cfg, "root_rays_per_view", 1024)),
    }
    invalid = {key: value for key, value in positive_values.items() if value <= 0}
    if invalid:
        raise ValueError(f"Geometry regularization values must be positive: {invalid}")
    if not offset_scales or any(value <= 0 for value in offset_scales):
        raise ValueError("tangent_offset_scales must contain positive values")
    if not fairness_scales or any(value <= 0 for value in fairness_scales):
        raise ValueError("curvature_variation_scales must contain positive values")

    start_iteration = int(getattr(cfg, "start_iteration", 500))
    warmup_iterations = int(getattr(cfg, "warmup_iterations", 2500))
    if start_iteration < 0 or warmup_iterations < 0:
        raise ValueError("Geometry regularization schedule values must be non-negative")

    return TangentCurvatureVariationLoss(
        tangent_weight=tangent_weight,
        fairness_weight=fairness_weight,
        offset_scales=offset_scales,
        fairness_scales=fairness_scales,
        fairness_scale=positive_values["fairness_scale"],
        max_cached_roots=positive_values["max_cached_roots"],
        roots_per_iteration=positive_values["roots_per_iteration"],
        auxiliary_roots=positive_values["auxiliary_roots"],
        support_neighbors=positive_values["support_neighbors"],
        robust_angle_degrees=float(getattr(cfg, "robust_angle_degrees", 20.0)),
        start_iteration=start_iteration,
        warmup_iterations=warmup_iterations,
        root_refresh_interval=positive_values["root_refresh_interval"],
        diagnostic_interval=positive_values["diagnostic_interval"],
        field_backend=str(getattr(cfg, "field_backend", "compiled")),
        root_backend=str(getattr(cfg, "root_backend", "analytic")),
        branch_backend=str(getattr(cfg, "branch_backend", "eager")),
        root_views_per_refresh=positive_values["root_views_per_refresh"],
        root_rays_per_view=positive_values["root_rays_per_view"],
        random_seed=int(getattr(cfg, "random_seed", seed + 700)),
        auxiliary_seed=int(getattr(cfg, "auxiliary_seed", seed + 3301)),
    )
