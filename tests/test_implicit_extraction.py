"""Compare the OptiX voxel field with the HRBF sum, including dense overlaps."""

import logging

import numpy as np
import pytest


@pytest.mark.parametrize("hard_support", [True, False])
def test_extraction_field(hard_support):
    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("CUDA required")
    ox = pytest.importorskip("optix")
    import cupy as cp

    from optix_extract_implicit import optix_impl_utils as impl

    ctx = impl.create_context(logging.getLogger(__name__))
    options = ox.PipelineCompileOptions(
        traversable_graph_flags=ox.TraversableGraphFlags.ALLOW_SINGLE_GAS,
        num_payload_values=2,
        num_attribute_values=0,
        exception_flags=ox.ExceptionFlags.NONE,
        pipeline_launch_params_variable_name="params",
    )
    module = impl.create_module(ctx, options, hard_support_3r=hard_support)
    groups = impl.create_program_groups(ctx, module)
    pipeline = impl.create_pipeline(ctx, groups, options)

    # Overlap more than 1024 supports. Their summed coefficients are a=-4, beta=(1,0,2).
    count = 2048
    centers = cp.zeros((count, 3), dtype=cp.float32)
    radii = cp.ones(count, dtype=cp.float32)
    a = cp.full(count, -4 / count, dtype=cp.float32)
    beta = cp.tile(cp.array([1, 0, 2], dtype=cp.float32) / count, (count, 1))
    gas = impl.create_acceleration_structure(ctx, impl.compute_spheres_bbox(centers, radii))
    sbt = impl.create_sbt(groups, centers, radii, beta)
    x = cp.asarray([0, 1, 4], dtype=cp.float32)
    y = cp.asarray([0, 1], dtype=cp.float32)

    def evaluate(start, length):
        return impl.launch_pipeline_implicit_fn(
            pipeline, sbt, gas, a, 0.25, x, y, -4.0, length, start
        ).get()

    field = evaluate(0, 32)
    yy, zz = np.ogrid[0:2, -4:4:0.25]
    xx = x.get()[:, None, None]
    d2 = xx**2 + yy**2 + zz**2
    weight = np.exp(-0.5 * d2) / (2 * np.pi)
    # Both slabs intersect the first two X columns. The last column is empty.
    active = (d2 <= 9) if hard_support else (xx < 3)
    expected = 0.5 + np.where(active, weight * (-4 + xx + 2 * zz), 0.0)
    np.testing.assert_allclose(field, expected, atol=4e-5, rtol=0)
    np.testing.assert_array_equal(evaluate(0, 17), field[:, :, :17])
    np.testing.assert_array_equal(evaluate(16, 16), field[:, :, 16:])
