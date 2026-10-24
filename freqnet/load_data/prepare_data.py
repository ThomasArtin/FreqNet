# Creates the JPEG version of CIFAR-10 (skips if it already exists)
# usage:
#   python prepare_data.py
#   python prepare_data.py --quality 50
#   python prepare_data.py --force      (delete and rebuild)

import argparse

import config
from data_utils import build_jpeg_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--quality", type=int, default=config.JPEG_QUALITY)
parser.add_argument("--force", action="store_true")
args = parser.parse_args()

build_jpeg_dataset(args.quality, args.force)