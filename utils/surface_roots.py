"""Verified zero-set root sampling for maintained geometry regularizers."""

import json
import time
from pathlib import Path

import torch

DIAGNOSTICS = []


def clear_diagnostics():
    """Clear process-local diagnostics before a new training run."""
    DIAGNOSTICS.clear()


def _pointcloud_fields(pointcloud):
    return (
        pointcloud.positions.detach(),
        pointcloud.get_scale().detach().reshape(-1),
        pointcloud.get_factor_a().detach().reshape(-1),
        pointcloud.get_factor_b().detach().reshape(-1),
        torch.nn.functional.normalize(pointcloud.normals.detach(), dim=1),
    )


@torch.no_grad()
def evaluate_global_implicit(pointcloud, points, point_chunk=16, support_chunk=16384):
    """Evaluate the same truncated world-space HRBF used by GUI first-hit."""
    if points.numel() == 0:
        return points.new_empty((0,))
    positions, radii, factor_a, factor_b, normals = _pointcloud_fields(pointcloud)
    values = []
    for query in points.split(point_chunk):
        f = torch.full((query.shape[0],), 0.5, dtype=query.dtype, device=query.device)
        for start in range(0, positions.shape[0], support_chunk):
            p = positions[start:start + support_chunk]
            r = radii[start:start + support_chunk]
            a = factor_a[start:start + support_chunk]
            beta = factor_b[start:start + support_chunk, None] * normals[start:start + support_chunk]
            delta = query[:, None, :] - p[None, :, :]
            dist2 = torch.sum(delta * delta, dim=2)
            r2 = r * r
            mask = dist2 <= 9.0 * r2[None, :]
            weight = torch.exp(-dist2 / (2.0 * r2[None, :])) / (2.0 * torch.pi)
            h = a[None, :] + torch.sum(delta * beta[None, :, :], dim=2) / r[None, :]
            f += torch.sum(torch.where(mask, weight * h, torch.zeros_like(weight)), dim=1)
        values.append(f)
    return torch.cat(values)


def _summarize_values(values):
    if values.numel() == 0:
        return {"count": 0}
    absolute = values.abs().float().cpu()
    return {
        "count": int(absolute.numel()),
        "abs_f_mean": float(absolute.mean()),
        "abs_f_median": float(absolute.median()),
        "abs_f_p90": float(torch.quantile(absolute, 0.90)),
        "abs_f_max": float(absolute.max()),
        "fraction_abs_f_le_1e-3": float((absolute <= 1e-3).float().mean()),
        "fraction_abs_f_le_1e-2": float((absolute <= 1e-2).float().mean()),
    }


def _record(mode, candidates, values, extra=None):
    row = {"mode": mode, "candidate_count": int(candidates.shape[0]), **_summarize_values(values)}
    if extra:
        row.update(extra)
    DIAGNOSTICS.append(row)
    print("GROWING_CANDIDATE_DIAGNOSTIC", json.dumps(row, sort_keys=True))


def make_legacy_diagnostic_proposer(original_proposer):
    @torch.no_grad()
    def proposer(pointcloud, camera, cfg_grow, ray_transmittance, hit_prim_idx,
                 max_prim_slice, supersampling=(1, 1)):
        candidates = original_proposer(
            pointcloud, camera, cfg_grow, ray_transmittance, hit_prim_idx,
            max_prim_slice, supersampling=supersampling,
        )
        values = evaluate_global_implicit(pointcloud, candidates)
        _record("legacy_projected_center", candidates, values)
        return candidates
    return proposer


def _eval_padded_implicit(sample_points, positions, radii, factor_a, factor_b, normals, valid):
    """Evaluate BxS samples against BxK padded per-ray supports."""
    batch, samples, _ = sample_points.shape
    output = torch.full((batch, samples), 0.5, dtype=sample_points.dtype, device=sample_points.device)
    beta = factor_b[..., None] * normals
    for start in range(0, samples, 32):
        query = sample_points[:, start:start + 32]
        delta = query[:, :, None, :] - positions[:, None, :, :]
        dist2 = torch.sum(delta * delta, dim=3)
        r2 = radii * radii
        active = valid[:, None, :] & (dist2 <= 9.0 * r2[:, None, :])
        weight = torch.exp(-dist2 / (2.0 * r2[:, None, :])) / (2.0 * torch.pi)
        h = factor_a[:, None, :] + torch.sum(delta * beta[:, None, :, :], dim=3) / radii[:, None, :]
        output[:, start:start + query.shape[1]] += torch.sum(
            torch.where(active, weight * h, torch.zeros_like(weight)), dim=2
        )
    return output


def _ray_sphere_supports(
    origins, dirs, positions, radii, znear, support_scan_chunk=16384,
    scan_ray_batch=16,
):
    """Return ascending indices of all 3r spheres intersected by each ray."""
    support_lists = []
    for ray_start in range(0, origins.shape[0], scan_ray_batch):
        ray_stop = min(ray_start + scan_ray_batch, origins.shape[0])
        o_scan = origins[ray_start:ray_stop]
        d_scan = dirs[ray_start:ray_stop]
        intersection_chunks = []
        for support_start in range(0, positions.shape[0], support_scan_chunk):
            support_stop = min(support_start + support_scan_chunk, positions.shape[0])
            p_scan = positions[support_start:support_stop]
            r_scan = radii[support_start:support_stop]
            rel = p_scan[None, :, :] - o_scan[:, None, :]
            center_t = torch.sum(rel * d_scan[:, None, :], dim=2)
            perpendicular2 = torch.clamp(
                torch.sum(rel * rel, dim=2) - center_t * center_t, min=0.0
            )
            support2 = 9.0 * r_scan[None, :] ** 2
            half = torch.sqrt(torch.clamp(support2 - perpendicular2, min=0.0))
            intersection_chunks.append(
                (perpendicular2 <= support2) & (center_t + half > float(znear))
            )
        all_intersections = torch.cat(intersection_chunks, dim=1)
        support_lists.extend(
            torch.nonzero(row, as_tuple=False).flatten()
            for row in all_intersections
        )
    return support_lists


@torch.no_grad()
def propose_verified_first_zero(pointcloud, camera, cfg_grow, ray_transmittance,
                                hit_prim_idx, max_prim_slice, supersampling=(1, 1)):
    from scripts.train import compute_camera_rays, device

    n_rays = int(getattr(cfg_grow, "n_rays", 1024) or 1024)
    max_candidates = int(getattr(cfg_grow, "max_candidates", 512) or 512)
    opacity_threshold = float(getattr(cfg_grow, "opacity_threshold", 0.5) or 0.5)
    selection = str(getattr(cfg_grow, "ray_selection", "random"))
    coarse_samples = int(getattr(cfg_grow, "root_coarse_samples", 512) or 512)
    bisection_steps = int(getattr(cfg_grow, "root_bisection_steps", 20) or 20)
    batch_size = int(getattr(cfg_grow, "root_ray_batch_size", 8) or 8)

    if tuple(supersampling) != (1, 1):
        raise RuntimeError("verified_first_zero requires supersampling=(1, 1)")
    if n_rays <= 0 or hit_prim_idx is None:
        return pointcloud.positions.new_empty((0, 3))

    ray_origins, ray_dirs = compute_camera_rays(camera)
    if ray_transmittance is None:
        opacity = pointcloud.positions.new_ones(ray_origins.numel() // 3)
        valid_ray_idx = torch.arange(opacity.numel(), device=device)
    else:
        opacity = 1.0 - ray_transmittance.detach().reshape(-1)
        valid_ray_idx = torch.nonzero(opacity >= opacity_threshold, as_tuple=False).flatten()
    if valid_ray_idx.numel() == 0:
        _record("verified_first_zero", pointcloud.positions.new_empty((0, 3)), opacity.new_empty((0,)))
        return pointcloud.positions.new_empty((0, 3))
    sample_count = min(n_rays, valid_ray_idx.numel())
    if selection == "topk":
        _, order = torch.topk(opacity[valid_ray_idx], k=sample_count, largest=True)
        ray_idx = valid_ray_idx[order]
    else:
        ray_idx = valid_ray_idx[torch.randperm(valid_ray_idx.numel(), device=device)[:sample_count]]

    origins = ray_origins.reshape(-1, 3)[ray_idx]
    dirs = ray_dirs.reshape(-1, 3)[ray_idx]
    positions_all, radii_all, factor_a_all, factor_b_all, normals_all = _pointcloud_fields(pointcloud)
    root_backend = str(getattr(cfg_grow, "root_backend", "analytic"))
    optix_result = None
    if root_backend in {"compare_optix", "optix"}:
        optix_result = cfg_grow.optix_root_finder(
            pointcloud, origins, dirs, cfg_grow.optix_context,
            tolerance=float(getattr(cfg_grow, "root_residual_tolerance", 1e-3)),
        )
        if root_backend == "optix":
            candidates = optix_result["roots"]
            values = optix_result["residuals"]
            if candidates.shape[0] > max_candidates:
                keep = torch.randperm(candidates.shape[0], device=device)[:max_candidates]
                candidates = candidates[keep]
                values = values[keep]
            _record("optix_slab_first_zero", candidates, values, {
                "selected_rays": int(sample_count),
                "pre_cap_candidate_count": int(len(optix_result["roots"])),
                "optix_launch_ms": float(optix_result["elapsed_ms"]),
                "optix_total_ms": float(optix_result["total_ms"]),
                "optix_initialization_ms": float(optix_result["initialization_ms"]),
                "overflow_count": int(optix_result["overflow_count"]),
                "truncation": "forward_slab",
            })
            return candidates.contiguous()
        torch.cuda.synchronize()
        optix_verify_started = time.perf_counter()
        optix_global_values = evaluate_global_implicit(pointcloud, optix_result["roots"])
        torch.cuda.synchronize()
        optix_result["global_verification_ms"] = 1000.0 * (
            time.perf_counter() - optix_verify_started
        )
        optix_result["raw_count"] = int(len(optix_result["roots"]))
        optix_result["ray_ids_raw"] = torch.nonzero(
            optix_result["valid_mask"], as_tuple=False
        ).flatten()
        optix_keep = optix_global_values.abs() <= float(
            getattr(cfg_grow, "root_residual_tolerance", 1e-3)
        )
        optix_valid_ray_ids = torch.nonzero(
            optix_result["valid_mask"], as_tuple=False
        ).flatten()[optix_keep]
        optix_result["roots_global"] = optix_result["roots"][optix_keep]
        optix_result["ray_ids_global"] = optix_valid_ray_ids
        optix_result["global_residuals"] = optix_global_values[optix_keep]

    # hit_prim_idx is a renderer scratch row overwritten slab by slab; it is not
    # a reliable exhaustive ray list. Reconstruct the exact conservative list
    # analytically from every 3r support sphere instead.
    support_scan_chunk = int(getattr(cfg_grow, "root_support_scan_chunk", 16384) or 16384)
    unique_rows = _ray_sphere_supports(
        origins, dirs, positions_all, radii_all, camera.znear,
        support_scan_chunk=support_scan_chunk,
    )
    max_hits = max((row.numel() for row in unique_rows), default=0)
    if max_hits == 0:
        _record("verified_first_zero", pointcloud.positions.new_empty((0, 3)), opacity.new_empty((0,)),
                {"selected_rays": int(sample_count), "bracketed_rays": 0})
        return pointcloud.positions.new_empty((0, 3))
    rows = torch.zeros((sample_count, max_hits), dtype=torch.long, device=device)
    valid = torch.zeros((sample_count, max_hits), dtype=torch.bool, device=device)
    for index, row in enumerate(unique_rows):
        rows[index, :row.numel()] = row
        valid[index, :row.numel()] = True

    roots = []
    root_ray_ids = []
    bracketed = 0
    rejected_discontinuities = 0
    root_tolerance = float(getattr(cfg_grow, "root_residual_tolerance", 1e-3) or 1e-3)
    for start in range(0, sample_count, batch_size):
        stop = min(start + batch_size, sample_count)
        idx = rows[start:stop]
        mask = valid[start:stop]
        o = origins[start:stop]
        d = dirs[start:stop]
        p = positions_all[idx]
        r = radii_all[idx]
        a = factor_a_all[idx]
        b = factor_b_all[idx]
        n = normals_all[idx]

        rel = p - o[:, None, :]
        center_t = torch.sum(rel * d[:, None, :], dim=2)
        perpendicular2 = torch.clamp(torch.sum(rel * rel, dim=2) - center_t * center_t, min=0.0)
        half = torch.sqrt(torch.clamp(9.0 * r * r - perpendicular2, min=0.0))
        intersects = mask & (perpendicular2 <= 9.0 * r * r) & (center_t + half > float(camera.znear))
        entry = torch.where(intersects, torch.clamp(center_t - half, min=float(camera.znear)), torch.full_like(center_t, float("inf")))
        exit = torch.where(intersects, center_t + half, torch.full_like(center_t, -float("inf")))
        t_min = entry.min(dim=1).values
        t_max = exit.max(dim=1).values
        valid_span = torch.isfinite(t_min) & torch.isfinite(t_max) & (t_max > t_min)
        if not valid_span.any():
            continue

        fractions = torch.linspace(0.0, 1.0, coarse_samples, device=device, dtype=o.dtype)
        t = t_min[:, None] + (t_max - t_min)[:, None] * fractions[None, :]
        samples = o[:, None, :] + t[:, :, None] * d[:, None, :]
        f = _eval_padded_implicit(samples, p, r, a, b, n, intersects)
        changes = (f[:, :-1] * f[:, 1:] <= 0.0) & valid_span[:, None]
        has_bracket = changes.any(dim=1)
        bracketed += int(has_bracket.sum())
        if not has_bracket.any():
            continue
        bracket_pairs = torch.nonzero(changes, as_tuple=False)
        bracket_rows, bracket_index = bracket_pairs[:, 0], bracket_pairs[:, 1]
        lo = t[bracket_rows, bracket_index]
        hi = t[bracket_rows, bracket_index + 1]
        f_lo = f[bracket_rows, bracket_index]
        oo, dd = o[bracket_rows], d[bracket_rows]
        pp, rr, aa, bb, nn, mm = p[bracket_rows], r[bracket_rows], a[bracket_rows], b[bracket_rows], n[bracket_rows], intersects[bracket_rows]
        for _ in range(bisection_steps):
            mid = 0.5 * (lo + hi)
            points = oo + mid[:, None] * dd
            f_mid = _eval_padded_implicit(points[:, None, :], pp, rr, aa, bb, nn, mm)[:, 0]
            left = f_lo * f_mid <= 0.0
            hi = torch.where(left, mid, hi)
            lo = torch.where(left, lo, mid)
            f_lo = torch.where(left, f_lo, f_mid)
        root_t = 0.5 * (lo + hi)
        root_points = oo + root_t[:, None] * dd
        root_f = _eval_padded_implicit(root_points[:, None, :], pp, rr, aa, bb, nn, mm)[:, 0]
        valid_root = root_f.abs() <= root_tolerance
        rejected_discontinuities += int((~valid_root).sum())
        # Keep the earliest genuinely verified root for each ray. Sign changes
        # caused solely by a hard 3r support cutoff fail the residual test.
        for local_ray in torch.unique(bracket_rows):
            candidates_for_ray = torch.nonzero((bracket_rows == local_ray) & valid_root, as_tuple=False).flatten()
            if candidates_for_ray.numel():
                first_valid = candidates_for_ray[torch.argmin(root_t[candidates_for_ray])]
                roots.append(root_points[first_valid:first_valid + 1])
                root_ray_ids.append(start + int(local_ray))

    candidates = torch.cat(roots, dim=0) if roots else pointcloud.positions.new_empty((0, 3))
    global_values = evaluate_global_implicit(pointcloud, candidates)
    pre_global_count = int(candidates.shape[0])
    global_keep = global_values.abs() <= root_tolerance
    rejected_global = int((~global_keep).sum())
    candidates = candidates[global_keep]
    global_values = global_values[global_keep]
    analytic_ray_ids = torch.as_tensor(root_ray_ids, device=device, dtype=torch.long)
    analytic_ray_ids = analytic_ray_ids[global_keep]
    if optix_result is not None:
        optix_by_ray = {
            int(ray): root
            for ray, root in zip(optix_result["ray_ids_global"], optix_result["roots_global"])
        }
        distances = [
            torch.linalg.norm(root - optix_by_ray[int(ray)])
            for ray, root in zip(analytic_ray_ids, candidates)
            if int(ray) in optix_by_ray
        ]
        shared = torch.stack(distances) if distances else candidates.new_empty((0,))
        optix_raw_by_ray = {
            int(ray): root
            for ray, root in zip(optix_result["ray_ids_raw"], optix_result["roots"])
        }
        raw_distances = [
            torch.linalg.norm(root - optix_raw_by_ray[int(ray)])
            for ray, root in zip(analytic_ray_ids, candidates)
            if int(ray) in optix_raw_by_ray
        ]
        raw_shared = (
            torch.stack(raw_distances) if raw_distances
            else candidates.new_empty((0,))
        )
        comparison = {
            "analytic_count": int(len(candidates)),
            "optix_raw_count": int(optix_result["raw_count"]),
            "optix_count": int(len(optix_result["roots_global"])),
            "shared_ray_count": int(len(shared)),
            "analytic_recall": float(len(shared) / max(len(candidates), 1)),
            "position_error_mean": float(shared.mean()) if len(shared) else None,
            "position_error_max": float(shared.max()) if len(shared) else None,
            "raw_shared_ray_count": int(len(raw_shared)),
            "raw_position_error_mean": float(raw_shared.mean()) if len(raw_shared) else None,
            "raw_position_error_median": float(raw_shared.median()) if len(raw_shared) else None,
            "raw_position_error_p90": float(torch.quantile(raw_shared, 0.9)) if len(raw_shared) else None,
            "raw_position_error_max": float(raw_shared.max()) if len(raw_shared) else None,
            "optix_launch_ms": float(optix_result["elapsed_ms"]),
            "optix_total_ms": float(optix_result["total_ms"]),
            "optix_global_verification_ms": float(optix_result["global_verification_ms"]),
            "optix_initialization_ms": float(optix_result["initialization_ms"]),
            "overflow_count": int(optix_result["overflow_count"]),
        }
        print("OPTIX_ROOT_COMPARISON", json.dumps(comparison, sort_keys=True))
        DIAGNOSTICS.append({"mode": "optix_root_comparison", **comparison})
    if candidates.shape[0] > max_candidates:
        keep = torch.randperm(candidates.shape[0], device=device)[:max_candidates]
        candidates = candidates[keep]
        global_values = global_values[keep]
    _record(
        "verified_first_zero", candidates, global_values,
        {
            "selected_rays": int(sample_count),
            "bracketed_rays": int(bracketed),
            "rejected_cutoff_discontinuities": int(rejected_discontinuities),
            "pre_global_candidate_count": pre_global_count,
            "rejected_global_residual": rejected_global,
            "coarse_samples": coarse_samples,
            "bisection_steps": bisection_steps,
            "root_residual_tolerance": root_tolerance,
        },
    )
    return candidates.contiguous()


def save_diagnostics(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as handle:
        json.dump(DIAGNOSTICS, handle, indent=2, sort_keys=True)
