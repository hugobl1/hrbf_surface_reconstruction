"""Round-trip trained HRBF parameters through the viewer's PLY reader."""

import numpy as np
import pytest
import torch

from convertpth_to_ply import checkpoint_to_ply
from scripts.ply import write_ply


@pytest.fixture
def load_model():
    if not torch.cuda.is_available():
        pytest.importorskip("simple_knn._C")
    from gui_utils.loaders import load_from_ply

    def load(path):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _ = load_from_ply(path, device=device)
        return model

    return load


@pytest.mark.parametrize("sh, sg", [(1, 0), (1, 3), (9, 7)])
def test_ply_round_trip(tmp_path, load_model, sh, sg):
    n = 6
    rng = torch.Generator().manual_seed(42)

    def rand(*shape):
        return torch.rand(n, *shape, generator=rng)

    positions, rgb, harmonics = rand(3), rand(3), rand(3, sh - 1)
    a, b, log_radii, normals = -rand(), rand(), -5 * rand(), rand(3)
    features, sharpness, axes = rand(3, sg), rand(sg), rand(sg, 3)
    scale = torch.tensor(0.58)
    checkpoint = (sh, positions, rgb, harmonics, a, b, log_radii, normals,
                  features, sharpness, axes, sg, rand(), rand(), scale)
    source, output = tmp_path / "model.pth", tmp_path / "model.ply"
    torch.save(checkpoint, source)
    checkpoint_to_ply(source, output)
    model = load_model(output)

    assert (model.harmonic_number, model.num_sph_gauss) == (sh, sg)
    actual = (model.positions, model.rgb, model.spherical_harmonics, model.factor_a,
              model.factor_b, model.radii, model.normals, model.sph_gauss_features,
              model.bandwidth_sharpness, model.lobe_axis, model.global_scale)
    torch.testing.assert_close(actual, (*checkpoint[1:11], scale), check_device=False)


def test_legacy_ply_log_radii(tmp_path, load_model):
    path = tmp_path / "legacy.ply"
    fields = "x y z nx ny nz sh0r sh0g sh0b s".split()
    log_radii = np.array([-2.0, -0.5], dtype=np.float32)
    assert write_ply(str(path), [np.zeros((2, 9), dtype=np.float32), log_radii], fields)
    model = load_model(path)
    torch.testing.assert_close(model.radii.cpu(), torch.from_numpy(log_radii))
    assert model.global_scale.item() == 0.0
