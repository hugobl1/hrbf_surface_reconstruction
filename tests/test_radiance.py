from pathlib import Path

import pytest

from utils.config_validation import ConfigValidationError, apply_overrides, load_config, validate_config

ROOT = Path(__file__).resolve().parents[1]


def test_radiance_mode():
    cfg = load_config(ROOT / "configs/dtu.yml")
    assert cfg.pointcloud.radiance_mode == "coupled"
    apply_overrides(cfg, ["pointcloud.radiance_mode"], ["decoupled"])
    validate_config(cfg)
    cfg.pointcloud.radiance_mode = "invalid"
    with pytest.raises(ConfigValidationError, match="radiance_mode"):
        validate_config(cfg)
    del cfg.pointcloud.radiance_mode
    validate_config(cfg)  # Legacy configurations


@pytest.mark.parametrize("coupled", [True, False])
def test_cuda_radiance_factor_and_gradient(coupled):
    if not pytest.importorskip("torch").cuda.is_available():
        pytest.skip("CUDA required")
    import cupy as cp

    # Start with nonzero geometry gradients. Only the color contribution
    # should disappear when switching to the paper's decoupled blend.
    source = (ROOT / "optix_raycasting/radiance.h").read_text() + r"""
    extern "C" __global__ void check(float* out) {
        float da = 1.f, db = 2.f;
        out[0] = radianceFactor(-2.f, 3.f);
        accumulateRadianceGradient(-2.f, 3.f, 0.5f, da, db);
        out[1] = da;
        out[2] = db;
    }
    """
    options = () if coupled else ("-DHERMITE_DECOUPLED_RADIANCE=1",)
    result = cp.empty(3, dtype=cp.float32)
    cp.RawKernel(source, "check", options=options)((1,), (1,), (result,))
    assert result.tolist() == ([8.5, -1.0, 3.5] if coupled else [1.0, 1.0, 2.0])
