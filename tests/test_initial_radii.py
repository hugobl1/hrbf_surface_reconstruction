from pathlib import Path

import pytest

from utils.config_validation import ConfigValidationError, apply_overrides, load_config, validate_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.yml")), ids=lambda p: p.stem)
def test_radius_options(path):
    cfg = load_config(path)
    ply = cfg.pointcloud.ply
    assert (ply.initial_radius_mode, ply.initial_radius_neighbors) == ("rms", 3)
    apply_overrides(cfg, ["pointcloud.ply.initial_radius_mode"], ["kth"])
    validate_config(cfg)
    ply.initial_radius_mode = "invalid"
    with pytest.raises(ConfigValidationError, match="initial_radius_mode"):
        validate_config(cfg)


def test_cuda_neighbor_distances():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from simple_knn._C import distCUDA2, distCUDAK

    # Cross the 1024-point CUDA block boundary. Exclude self in the reference.
    points = torch.rand(1031, 3, generator=torch.Generator().manual_seed(42))
    d2 = (points[:, None] - points[None, :]).square().sum(dim=-1)
    neighbors = d2.fill_diagonal_(torch.inf).topk(24, largest=False).values
    gpu = points.cuda()
    for k in (1, 3, 6, 12, 24):
        rms2 = distCUDAK(gpu, k)
        kth2 = distCUDAK(gpu, k, kth=True)
        torch.testing.assert_close(rms2.cpu(), neighbors[:, :k].mean(dim=1))
        torch.testing.assert_close(kth2.cpu(), neighbors[:, k - 1])
    assert torch.equal(distCUDA2(gpu), distCUDAK(gpu, 3))
