# FreqNet

CSE 681 project 13 - compressed-domain image classification.

## Setup

Python 3.12

```
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Prepare data

```
python prepare_data.py
```

Creates `data/cifar10_jpeg_q75/train/<class>/*.jpg` and `data/cifar10_jpeg_q75/test/...`

Fingerprint (should be the same for all of us):

- A:
- B:
- C:

## Settings

In `config.py`: CIFAR-10 from Hugging Face (`uoft-cs/cifar10`), JPEG quality 75, 4:2:0, seed 42.

## Tests

```
pytest
```
