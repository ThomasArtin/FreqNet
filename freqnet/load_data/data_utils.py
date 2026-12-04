import hashlib
import json

import shutil

import jpeglib
import numpy as np
import PIL
from PIL import Image
from tqdm import tqdm

import config


def load_cifar10():
    from datasets import load_dataset
    ds = load_dataset(config.DATASET_NAME, revision=config.DATASET_REVISION)
    class_names = ds["train"].features["label"].names
    return ds, class_names


def save_jpeg(img, path, quality, subsampling):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(path, "JPEG", quality=quality, subsampling=subsampling)


def save_split(split_data, out_dir, class_names, quality, subsampling):
    # saves each image as out_dir/<class>/<index>.jpg
    count = 0
    for i, item in enumerate(tqdm(split_data, desc=out_dir.name)):
        label = class_names[item["label"]]
        save_jpeg(item["img"], out_dir / label / f"{i:05d}.jpg", quality, subsampling)
        count += 1
    return count


def count_images(data_dir):
    counts = {}
    for split_dir in sorted(data_dir.iterdir()):
        if split_dir.is_dir():
            counts[split_dir.name] = len(list(split_dir.rglob("*.jpg")))
    return counts


def check_one_image(data_dir):
    path = next(data_dir.rglob("*.jpg"))
    img = Image.open(path)
    return img.size == (32, 32) and img.mode == "RGB"


def get_fingerprint(data_dir):
    # same fingerprint = same files, so we can compare our datasets
    h = hashlib.sha256()
    for path in sorted(data_dir.rglob("*.jpg")):
        h.update(path.relative_to(data_dir).as_posix().encode())
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def save_settings(data_dir, settings):
    settings["pillow_version"] = PIL.__version__
    with open(data_dir / "settings.json", "w") as f:
        json.dump(settings, f, indent=2)


def build_jpeg_dataset(quality=config.JPEG_QUALITY, force=False):
    # creates the jpeg dataset if it doesn't exist yet, then checks it
    out_dir = config.get_jpeg_dir(quality)

    if out_dir.exists() and not force:
        print("data already exists:", out_dir)
    else:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        print("creating data in:", out_dir)
        ds, class_names = load_cifar10()
        for split in ["train", "test"]:
            n = save_split(ds[split], out_dir / split, class_names, quality, config.JPEG_SUBSAMPLING)
            print(split, "saved:", n)

    counts = count_images(out_dir)
    image_ok = check_one_image(out_dir)
    fingerprint = get_fingerprint(out_dir)

    print("counts:", counts)
    print("image ok:", image_ok)
    print("fingerprint:", fingerprint)

    save_settings(out_dir, {
        "dataset": config.DATASET_NAME,
        "revision": config.DATASET_REVISION,
        "quality": quality,
        "subsampling": "4:2:0",
        "counts": counts,
        "fingerprint": fingerprint,
    })

    if counts == config.EXPECTED_COUNTS and image_ok:
        print("OK")
    else:
        print("ERROR: check the counts (use force=True to rebuild)")

    return out_dir


def load_rgb(split, quality=config.JPEG_QUALITY):
    # for the RGB baseline: decodes the jpegs with jpeglib, in the same order and with
    # the same labels as load_dct, so both models get the same train/val split
    split_dir = config.get_jpeg_dir(quality) / split
    files = sorted(split_dir.rglob("*.jpg"), key=lambda p: int(p.stem))
    class_names = sorted(d.name for d in split_dir.iterdir() if d.is_dir())
    return {
        "images": np.stack([jpeglib.read_spatial(str(p)).spatial for p in tqdm(files, desc=split)]),
        "labels": np.array([class_names.index(p.parent.name) for p in files], dtype=np.int64),
        "class_names": np.array(class_names),
    }
