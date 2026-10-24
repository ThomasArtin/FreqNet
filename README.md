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
| 2 | Extract DCT coefficients from the JPEGs (for Student B) | Next |
| 3 | Literature table + report parts for M1 | Todo |
| 4 | Train RGB ResNet baseline | Todo (M2) |
| 5 | Measure decode + inference time | Todo (M3) |

### What phase 1 does

1. Downloads CIFAR-10 from Hugging Face (`uoft-cs/cifar10`, 50k train / 10k test).
   The original images are PNG (no compression).
2. Saves every image as a JPEG file (quality 75, 4:2:0) into class folders.
3. Checks the result: image counts, image size (32x32 RGB), and a fingerprint.

If the data folder doesn't exist, the code creates it. If it exists, it skips building and only runs the checks.

---

## Setup

Use **Python 3.12** (torch doesn't support 3.15 yet).

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Get the data

From the folder that has `prepare_data.py` (`freqnet/load_data/`):

```
python prepare_data.py
```

Other options:

```
python prepare_data.py --force        # delete and rebuild
python prepare_data.py --quality 50   # another JPEG quality (saved in a separate folder)
```

Or from a notebook:

```python
from data_utils import build_jpeg_dataset
jpeg_dir = build_jpeg_dataset()
```

The first run takes a few minutes (download + 60,000 images). Next runs are fast.

### Output

```
data/cifar10_jpeg_q75/
    settings.json          # how the data was made + counts + fingerprint
    train/                 # 50,000 images
        airplane/00000.jpg
        automobile/...
        ... (10 class folders)
    test/                  # 10,000 images
        ... (same 10 folders)
```

The folder name is the label. File names are the image index in the original split.
This works directly with `torchvision.datasets.ImageFolder`.

### Fingerprint

At the end the script prints a fingerprint (a hash of all files).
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

All in `config.py`:

| Setting | Value |
|---|---|
| Dataset | `uoft-cs/cifar10` on Hugging Face, pinned revision |
| Split | official CIFAR-10 split, 50,000 train / 10,000 test |
| JPEG encoder | Pillow |
| JPEG quality | 75 |
| Chroma subsampling | 4:2:0 |
| Seed | 42 |

Citation: Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", Tech Report, 2009.

---

## Files

| File | What it does |
|---|---|
| `config.py` | all settings and paths |
| `data_utils.py` | load CIFAR-10, save JPEGs, count/check/fingerprint, `build_jpeg_dataset()` |
| `prepare_data.py` | script that builds the dataset |
| `test_data_utils.py` | tests (`pytest`) |
| `explore_data.ipynb` | look at images, original vs JPEG, check the data |

## Tests

```
pip install pytest
pytest
```

---

## For the team

- **Student B:** the JPEG files are your input. DCT files come in phase 2.
  Tell me what format you need (shape, Y only or Y+Cb+Cr, file type).
- **Student C:** the baseline will be trained on these same JPEG files (not the original PNGs),
  so both models see the same input. Please share the timing protocol early.

## Notes

- `data/` and `.venv/` are not pushed to GitHub. Everyone builds the data locally.
- Code scaffolding was AI-assisted; everything was run and checked by me.