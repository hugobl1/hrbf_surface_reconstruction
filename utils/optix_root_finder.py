"""Experimental OptiX first-zero finder following the renderer slab march."""

import time

import cupy as cp
import optix as ox
import torch
from torch.utils.dlpack import from_dlpack, to_dlpack

from optix_raycasting import optix_utils as u_ox


class OptixSlabRootFinder:
    def __init__(self, ctx):
        started = time.perf_counter()
        options = ox.PipelineCompileOptions(
            traversable_graph_flags=ox.TraversableGraphFlags.ALLOW_SINGLE_GAS,
            num_payload_values=1,
            num_attribute_values=0,
            exception_flags=ox.ExceptionFlags.NONE,
            pipeline_launch_params_variable_name="params",
        )
        self.module = u_ox.create_module(ctx, options, stage="root_first_hit")
        self.program_groups = u_ox.create_program_groups(ctx, self.module)
        self.pipeline = u_ox.create_pipeline(ctx, self.program_groups, options)
        self.initialization_ms = 1000.0 * (time.perf_counter() - started)

    @staticmethod
    def _cupy(tensor):
        return cp.from_dlpack(to_dlpack(tensor.detach().contiguous()))

    def __call__(self, pointcloud, origins, directions, context, tolerance=1e-3):
        total_started = time.perf_counter()
        # Keep the Torch owners alive for the complete OptiX launch. Some of
        # these fields are computed tensors rather than persistent parameters.
        torch_positions = pointcloud.positions.detach().contiguous()
        torch_radii = pointcloud.get_scale().detach().reshape(-1).contiguous()
        torch_factor_a = pointcloud.get_factor_a().detach().reshape(-1).contiguous()
        torch_factor_b = pointcloud.get_factor_b().detach().reshape(-1).contiguous()
        torch_normals = torch.nn.functional.normalize(
            pointcloud.normals.detach(), dim=1
        ).contiguous()
        positions = self._cupy(torch_positions)
        radii = self._cupy(torch_radii)
        factor_a = self._cupy(torch_factor_a)
        factor_b = self._cupy(torch_factor_b)
        normals = self._cupy(torch_normals)
        cp_origins = self._cupy(origins)
        cp_directions = self._cupy(directions)
        boxes = u_ox.compute_spheres_bbox(positions, radii)
        bbox_min = boxes[:, :3].min(axis=0)
        bbox_max = boxes[:, 3:].max(axis=0)
        sbt = u_ox.create_sbt(self.program_groups, positions, radii, normals)
        started = time.perf_counter()
        roots, root_t, residuals, valid, overflow = u_ox.launch_root_first_hit(
            self.pipeline, sbt, context["gas"], bbox_min, bbox_max,
            cp_origins, cp_directions, factor_a, factor_b, positions, radii,
            normals, int(context["max_prim_slice"]), tolerance,
            float(pointcloud.get_global_scale().detach()),
        )
        elapsed_ms = 1000.0 * (time.perf_counter() - started)
        valid_t = from_dlpack(valid).bool()
        payload = {
            "roots": from_dlpack(roots)[valid_t].clone(),
            "root_t": from_dlpack(root_t)[valid_t].clone(),
            "residuals": from_dlpack(residuals)[valid_t].clone(),
            "valid_mask": valid_t.clone(),
            "overflow_count": int(from_dlpack(overflow).sum()),
            "elapsed_ms": elapsed_ms,
            "initialization_ms": self.initialization_ms,
        }
        payload["total_ms"] = 1000.0 * (time.perf_counter() - total_started)
        return payload
