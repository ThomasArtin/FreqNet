# FreqNet

CSE 681 - Project 13: Compressed-Domain Image Classification

The idea: classify JPEG images directly from their DCT coefficients (without fully decoding them)
and compare accuracy and speed with a normal ResNet trained on RGB pixels.

- Student A: data pipeline + RGB ResNet baseline
- Student B: DCT-domain model
- Student C: evaluation (accuracy vs speed)

---

## Student A progress

| Phase | What | Status |
|---|---|---|
| 0 | Project setup (Python 3.12, venv, repo) | Done |
| 1 | Download CIFAR-10 and save it as JPEG | Done |
| 2 | Extract DCT coefficients from the JPEGs (for Student B) | Done |
| 3 | Literature table + report parts for M1 | Next |
| 4 | Train RGB ResNet baseline | Todo (M2) |
| 5 | Measure decode + inference time | Todo (M3) |

### What phase 1 does (JPEG)

1. Downloads CIFAR-10 from Hugging Face (`uoft-cs/cifar10`, 50k train / 10k test).
   The original images are PNG (no compression).
2. Saves every image as a JPEG file (quality 75, 4:2:0) into class folders.
3. Checks the result: image counts, image size (32x32 RGB), and a fingerprint.

### What phase 2 does (DCT)

1. Reads the DCT coefficients directly from each JPEG file with `jpeglib` (no decoding to pixels).
2. Multiplies them by the JPEG quantization table to get the real (dequantized) values.
3. Saves all images of a split in one `.npz` file.
4. Checks the result: rebuilds the Y (brightness) channel from the DCT and compares it
   with the normally decoded image. Error around 1 means the values are correct.

If a data folder doesn't exist, the code creates it (the DCT step also builds the JPEGs first if needed).
If it exists, it skips building and only runs the checks.

---

## Setup

Use **Python 3.12** (torch doesn't support 3.15 yet).

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Get the data

Run from the `FreqNet` folder:

```
python freqnet/load_data/prepare_data.py   # JPEG images
python freqnet/load_data/prepare_dct.py    # DCT coefficients (also builds the JPEGs if missing)
```

Other options (both scripts):

```
--force        # delete and rebuild
--quality 50   # another JPEG quality (saved in a separate folder)
```

Or from `main.ipynb` (see the first cells):

```python
from data_utils import build_jpeg_dataset
from dct_utils import build_dct_dataset

jpeg_dir = build_jpeg_dataset()
dct_dir = build_dct_dataset()
```

The first run takes a few minutes (download + 60,000 images). Next runs are fast.

### Output

```
data/
    cifar10_jpeg_q75/
        settings.json          # how the data was made + counts + fingerprint
        train/                 # 50,000 images
            airplane/00000.jpg
            automobile/...
            ... (10 class folders)
        test/                  # 10,000 images
            ... (same 10 folders)
    cifar10_dct_q75/
        train.npz              # ~154 MB
        test.npz               # ~31 MB
```

JPEG: the folder name is the label, file names are the image index in the original split.
This works directly with `torchvision.datasets.ImageFolder`.

DCT: each `.npz` contains

| Key | Shape (train) | Meaning |
|---|---|---|
| `y` | (50000, 4, 4, 64) | brightness DCT, one 8x8 block per 8x8 pixels |
| `cb` | (50000, 2, 2, 64) | blue color DCT (half size because of 4:2:0) |
| `cr` | (50000, 2, 2, 64) | red color DCT |
| `labels` | (50000,) | class index 0-9 |
| `class_names` | (10,) | airplane, automobile, ... |

Values are dequantized DCT coefficients (int16). The 64 values are the 8x8 block in row order,
index 0 is the DC value (top-left). Test has the same keys with 10,000 images.

Load it with:

```python
import numpy as np
data = np.load("data/cifar10_dct_q75/train.npz")
y, cb, cr, labels = data["y"], data["cb"], data["cr"], data["labels"]
```

### Fingerprint

At the end `prepare_data.py` prints a fingerprint (a hash of all JPEG files).
If we all get the same fingerprint, we all have exactly the same data.
Please run it and add yours:

| Student | Fingerprint |
|---|---|
| A | |
| B | |
| C | |

If yours is different, compare `pip freeze` (the Pillow version can change the JPEG bytes).

---

## Settings (decided, please don't change without telling the team)

All in `freqnet/load_data/config.py`:

| Setting | Value |
|---|---|
| Dataset | `uoft-cs/cifar10` on Hugging Face, pinned revision |
| Split | official CIFAR-10 split, 50,000 train / 10,000 test |
| JPEG encoder | Pillow |
| JPEG quality | 75 |
| Chroma subsampling | 4:2:0 |
| DCT reader | jpeglib |
| Seed | 42 |

Citation: Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", Tech Report, 2009.

---

## Files

Student A files are in `freqnet/load_data/`:

| File | What it does |
|---|---|
| `config.py` | all settings and paths |
| `data_utils.py` | load CIFAR-10, save JPEGs, count/check/fingerprint, `build_jpeg_dataset()` |
| `prepare_data.py` | script that builds the JPEG dataset |
| `dct_utils.py` | read DCT from JPEG, check it, `build_dct_dataset()`, `load_dct()` |
| `prepare_dct.py` | script that builds the DCT dataset |
| `test_data_utils.py` | tests for the JPEG part |
| `test_dct_utils.py` | tests for the DCT part |

In the root:

| File | What it does |
|---|---|
| `main.ipynb` | builds/checks the data, shows images, original vs JPEG, DCT demo, frequency chart |

Note for the notebook: the first cell adds `freqnet/load_data` to the path.
After changing a `.py` file, restart the kernel and run all cells.

## Tests

```
python -m pytest freqnet/load_data
```

---

## For the team

- **Student B:** the DCT data is ready. Run `python freqnet/load_data/prepare_dct.py`
  and load `data/cifar10_dct_q75/train.npz` (format above). Tell me if you need a different format.
- **Student C:** the baseline will be trained on these same JPEG files (not the original PNGs),
  so both models see the same input. Please share the timing protocol early.

## Notes

- `data/` and `.venv/` are not pushed to GitHub. Everyone builds the data locally.
- Code scaffolding was AI-assisted; everything was run and checked by me.