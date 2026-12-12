# FreqNet

CSE 681, Project 13: compressed-domain image classification. We classify CIFAR-10 images
directly from the DCT coefficients stored in their JPEG files, without decoding back to pixels,
and compare accuracy and runtime against a ResNet trained on the decoded RGB images. Both models
see the same JPEG files, so the only difference is the input representation.

## Setup

Requires **Python 3.11 or newer** (PyTorch has no wheels for 3.15 yet).

```
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

`prepare_data.py` downloads CIFAR-10 from Hugging Face (`uoft-cs/cifar10`) and writes it as JPEG
files in per-class folders. `prepare_dct.py` reads the DCT coefficients straight out of those
JPEGs with `jpeglib`, dequantizes them, and stores each split as one `.npz` file. Both scripts
skip existing output and only re-run their checks in that case.

```
python freqnet/load_data/prepare_data.py   # JPEG images
python freqnet/load_data/prepare_dct.py    # DCT coefficients
```

Options: `--force` rebuilds from scratch, `--quality 50` uses another JPEG quality. The first run
takes a few minutes.

Output layout:

```
data/
    cifar10_jpeg_q75/{train,test}/<class>/<index>.jpg   # ImageFolder-compatible
    cifar10_dct_q75/{train,test}.npz
```

Each `.npz` contains `y`, `cb`, `cr` (DCT coefficients), `labels`, and `class_names`. Arrays are
`(block row, block column, coefficient)`:

| Key | Shape (train) | Meaning |
|---|---|---|
| `y` | (50000, 4, 4, 64) | brightness DCT |
| `cb` | (50000, 2, 2, 64) | blue chroma DCT (half size, 4:2:0) |
| `cr` | (50000, 2, 2, 64) | red chroma DCT |
| `labels` | (50000,) | class index 0-9 |

`DCTLateConcatResNet` expects the coefficients on the channel axis:

```python
import numpy as np, torch
data = np.load("data/cifar10_dct_q75/train.npz")
y = torch.from_numpy(data["y"]).permute(0, 3, 1, 2).float()  # (50000, 64, 4, 4)
```

Data settings (dataset revision, JPEG quality, subsampling, seed) live in
`freqnet/load_data/config.py`.

## Usage

`main.ipynb` builds and checks the data, visualizes originals vs JPEG and the DCT
representation, plots model cost and architecture diagrams, and trains the 30-epoch RGB and
DCT baseline models. The augmentation runs used for the M2 report are separate notebooks:
`main_rgb.ipynb` and `main_rgb_60.ipynb` for the RGB baseline with flip, shift and mean/std
normalization, and `main_shift*.ipynb` for the DCT translation and dequantization-noise
variants. `main_ablation_bands.ipynb` is the M3 frequency-band ablation: it retrains the DCT
model on the first `k` zigzag coefficients of each block (`k` = 1, 3, 6, 10, 21, 36, 64) and
plots test accuracy against `k`. Every notebook's first cell adds `freqnet/load_data` to the import path; restart the
kernel after changing a module.

## Repository layout

| Path | Contents |
|---|---|
| `freqnet/load_data/config.py` | settings and paths |
| `freqnet/load_data/data_utils.py` | JPEG pipeline, `build_jpeg_dataset()` |
| `freqnet/load_data/dct_utils.py` | DCT pipeline, `build_dct_dataset()`, `load_dct()` |
| `freqnet/load_data/prepare_*.py` | command-line entry points |
| `freqnet/cifar_resnet.py` | RGB baseline, `CIFARResNet` |
| `freqnet/dct_late_concat_resnet.py` | DCT model, `DCTLateConcatResNet`; `num_coefficients=k` keeps the first `k` zigzag coefficients |
| `freqnet/zigzag.py` | JPEG zigzag order of the 64 coefficients, `ZIGZAG` |
| `freqnet/rgb_data.py` | RGB loader and `HorizontalFlip` |
| `freqnet/augment_dct.py` | DCT flip, translation, requantization and dequantization noise |
| `freqnet/augment_rgb.py` | pixel flip and translation |
| `freqnet/train.py` | training loop, datasets, split and loaders |
| `freqnet/metrics.py` | accuracy, confusion matrix, decode and inference timing |
| `freqnet/layers.py` | shared `conv3x3` and `ResidualBlock` |
| `freqnet/utils.py` | `count_parameters`, `count_macs`, `summarize` |
| `freqnet/viz.py` | `plot_architectures` |
| `runs/` | executed notebooks from the Colab runs, with all outputs |
| `milestones/` | M1, M2 and M3 reports (LaTeX, PDF) and figures |

## Tests

```
python -m pytest freqnet/load_data
python -m pytest freqnet/test_zigzag.py
```

## Status

M3 is complete. Both models are trained with the matched 60-epoch recipe (seed 42). The final
report is `milestones/m3_final.pdf`.

| Model | Top-1 (%) | Top-5 (%) | Params (M) | MACs (M) | End-to-end (µs) |
|---|---|---|---|---|---|
| RGB ResNet-56 | 89.48 | 99.57 | 0.856 | 125.75 | 10497.1 |
| DCT late-concat | 78.68 | 98.82 | 0.787 | 6.69 | 3188.0 |

Frequency-band ablation (DCT model, first `k` zigzag coefficients per block):

| k | 1 | 3 | 6 | 10 | 21 | 36 | 64 |
|---|---|---|---|---|---|---|---|
| Top-1 (%) | 48.57 | 64.06 | 70.13 | 74.20 | 77.28 | 78.32 | 78.88 |

`data/` and `.venv/` are generated locally and not committed.
