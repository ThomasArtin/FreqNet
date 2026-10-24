import numpy as np
from PIL import Image

from data_utils import save_jpeg, save_split
from dct_utils import check_reconstruction, dct_mosaic, extract_split, read_dct

CLASSES = ["airplane", "automobile", "bird"]


def make_fake_data(n):
    # smooth images (like real photos) instead of pure noise
    data = []
    for i in range(n):
        x = np.linspace(0, 255, 32)
        pixels = np.stack([np.add.outer(x, x) / 2, np.tile(x, (32, 1)), np.full((32, 32), 40 * i % 255)], axis=2)
        data.append({"img": Image.fromarray(pixels.astype(np.uint8)), "label": i % 3})
    return data


def test_read_dct_shapes(tmp_path):
    save_jpeg(make_fake_data(1)[0]["img"], tmp_path / "a.jpg", 75, 2)
    y, cb, cr = read_dct(tmp_path / "a.jpg")
    assert y.shape == (4, 4, 64)
    assert cb.shape == (2, 2, 64)
    assert cr.shape == (2, 2, 64)


def test_reconstruction_is_close(tmp_path):
    save_jpeg(make_fake_data(1)[0]["img"], tmp_path / "a.jpg", 75, 2)
    assert check_reconstruction(tmp_path / "a.jpg") < 2


def test_mosaic_shape():
    assert dct_mosaic(np.zeros((4, 4, 64))).shape == (32, 32)


def test_extract_split_keeps_order_and_labels(tmp_path):
    save_split(make_fake_data(6), tmp_path / "train", CLASSES, 75, 2)
    data = extract_split(tmp_path / "train")
    assert data["y"].shape == (6, 4, 4, 64)
    assert data["cb"].shape == (6, 2, 2, 64)
    assert list(data["labels"]) == [0, 1, 2, 0, 1, 2]
    assert list(data["class_names"]) == CLASSES