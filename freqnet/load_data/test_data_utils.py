import numpy as np
from PIL import Image

from data_utils import check_one_image, count_images, get_fingerprint, save_jpeg, save_split

CLASSES = ["airplane", "automobile", "bird"]


def make_fake_data(n):
    rng = np.random.default_rng(0)
    data = []
    for i in range(n):
        pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        data.append({"img": Image.fromarray(pixels), "label": i % 3})
    return data


def test_save_jpeg(tmp_path):
    img = make_fake_data(1)[0]["img"]
    save_jpeg(img, tmp_path / "a.jpg", 75, 2)
    saved = Image.open(tmp_path / "a.jpg")
    assert saved.format == "JPEG"
    assert saved.size == (32, 32)


def test_low_quality_is_smaller(tmp_path):
    img = make_fake_data(1)[0]["img"]
    save_jpeg(img, tmp_path / "low.jpg", 10, 2)
    save_jpeg(img, tmp_path / "high.jpg", 95, 2)
    assert (tmp_path / "low.jpg").stat().st_size < (tmp_path / "high.jpg").stat().st_size


def test_save_split(tmp_path):
    n = save_split(make_fake_data(6), tmp_path / "train", CLASSES, 75, 2)
    assert n == 6
    assert (tmp_path / "train" / "airplane" / "00000.jpg").exists()
    assert (tmp_path / "train" / "bird" / "00005.jpg").exists()


def test_count_and_check(tmp_path):
    save_split(make_fake_data(5), tmp_path / "train", CLASSES, 75, 2)
    save_split(make_fake_data(2), tmp_path / "test", CLASSES, 75, 2)
    assert count_images(tmp_path) == {"test": 2, "train": 5}
    assert check_one_image(tmp_path)


def test_fingerprint(tmp_path):
    save_split(make_fake_data(4), tmp_path / "a", CLASSES, 75, 2)
    save_split(make_fake_data(4), tmp_path / "b", CLASSES, 75, 2)
    save_split(make_fake_data(4), tmp_path / "c", CLASSES, 50, 2)
    assert get_fingerprint(tmp_path / "a") == get_fingerprint(tmp_path / "b")
    assert get_fingerprint(tmp_path / "a") != get_fingerprint(tmp_path / "c")
