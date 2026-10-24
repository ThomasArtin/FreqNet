from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SEED = 42

DATASET_NAME = "uoft-cs/cifar10"
DATASET_REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"  # None = latest

JPEG_QUALITY = 75
JPEG_SUBSAMPLING = 2  # 2 means 4:2:0

EXPECTED_COUNTS = {"train": 50000, "test": 10000}


def get_jpeg_dir(quality=JPEG_QUALITY):
    return DATA_DIR / f"cifar10_jpeg_q{quality}"


def get_dct_dir(quality=JPEG_QUALITY):
    return DATA_DIR / f"cifar10_dct_q{quality}"