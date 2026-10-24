# Extracts the DCT coefficients from the JPEG files (for Student B)
# creates the jpeg data first if it's missing
# usage (from FreqNet):
#   python freqnet/load_data/prepare_dct.py
#   python freqnet/load_data/prepare_dct.py --force

import argparse

import config
from dct_utils import build_dct_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--quality", type=int, default=config.JPEG_QUALITY)
parser.add_argument("--force", action="store_true")
args = parser.parse_args()

build_dct_dataset(args.quality, args.force)