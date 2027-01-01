import numpy as np
import pytest
from PIL import Image

from scene.dataset_readers import readIDRCameras


def write_view(root, pixels):
    (root / "image").mkdir(parents=True)
    Image.fromarray(np.array([pixels], dtype=np.uint8)).save(root / "image/view_101.png")
    np.savez(root / "cameras_sphere.npz", world_mat_0=np.eye(4), scale_mat_0=np.eye(4))


def test_idr_mask_matches_background(tmp_path):
    root = tmp_path / "data.v1"
    red, green = [255, 0, 0], [0, 255, 0]
    write_view(root, [red, green])
    (root / "mask").mkdir()
    Image.fromarray(np.array([[255, 0]], dtype=np.uint8)).save(root / "mask/view_101.png")

    (white,), _ = readIDRCameras(root)
    (black,), _ = readIDRCameras(root, white_background=False)
    (raw,), _ = readIDRCameras(root, apply_object_masks=False)
    assert white.image_name == "view_101" and white.uid == 101
    np.testing.assert_array_equal(white.image, [[red, [255, 255, 255]]])
    np.testing.assert_array_equal(black.image, [[red, [0, 0, 0]]])
    np.testing.assert_array_equal(raw.image, [[red, green]])
    np.testing.assert_array_equal(raw.mask, [[[1, 0]]])


def test_idr_alpha_without_external_mask(tmp_path):
    write_view(tmp_path, [[255, 0, 0, a] for a in (0, 128, 255)])
    (view,), _ = readIDRCameras(tmp_path, white_background=False)
    np.testing.assert_allclose(view.mask, [[[0, 128 / 255, 1]]], atol=1e-6)
    np.testing.assert_array_equal(np.asarray(view.image)[0, :, 0], [0, 128, 255])


def test_idr_combines_alpha_and_mask(tmp_path):
    write_view(tmp_path, [[255, 0, 0, 128]])
    (tmp_path / "mask").mkdir()
    Image.new("L", (1, 1), 128).save(tmp_path / "mask/view_101.png")
    (view,), _ = readIDRCameras(tmp_path, white_background=False)
    np.testing.assert_allclose(view.mask, [[[(128 / 255) ** 2]]], atol=1e-6)
    assert view.image.getpixel((0, 0)) == (64, 0, 0)


def test_idr_rejects_incomplete_masks(tmp_path):
    write_view(tmp_path, [[255, 0, 0]])
    Image.new("RGB", (1, 1)).save(tmp_path / "image/view_102.png")
    (tmp_path / "mask").mkdir()
    Image.new("L", (1, 1), 255).save(tmp_path / "mask/view_101.png")
    with pytest.raises(ValueError, match="one mask per image"):
        readIDRCameras(tmp_path)
