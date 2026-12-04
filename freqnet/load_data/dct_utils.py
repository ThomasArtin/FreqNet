import numpy as np
import jpeglib
from PIL import Image
from tqdm import tqdm

import config
from data_utils import build_jpeg_dataset


def read_dct(path):
    # reads the DCT coefficients from a jpeg WITHOUT decoding it to pixels
    # for a 32x32 image with 4:2:0:
    #   y  -> (4, 4, 64)   one 8x8 block per 8x8 pixels
    #   cb -> (2, 2, 64)   color is stored at half size
    #   cr -> (2, 2, 64)
    # the 64 values are the 8x8 block in row order (index 0 = DC, top-left)
    im = jpeglib.read_dct(str(path))
    qt = im.qt.astype(np.int32)
    t = im.quant_tbl_no

    # the file stores quantized numbers, multiply by the quant table to get the real values
    y = im.Y.astype(np.int32) * qt[t[0]]
    cb = im.Cb.astype(np.int32) * qt[t[1]]
    cr = im.Cr.astype(np.int32) * qt[t[2]]

    def to_64(blocks):
        h, w = blocks.shape[:2]
        return blocks.reshape(h, w, 64).astype(np.int16)

    return to_64(y), to_64(cb), to_64(cr)


def read_quant_tables(path):
    # the luma and chroma quantization tables of a jpeg, 64 values each in the same order as read_dct
    # (all our jpegs use the same quality, so one file is enough)
    im = jpeglib.read_dct(str(path))
    t = im.quant_tbl_no
    return im.qt[t[0]].reshape(64).astype(np.float32), im.qt[t[1]].reshape(64).astype(np.float32)


def dct_matrix():
    # 8x8 DCT matrix (same DCT that JPEG uses)
    c = np.zeros((8, 8))
    for k in range(8):
        for n in range(8):
            a = np.sqrt(1 / 8) if k == 0 else np.sqrt(2 / 8)
            c[k, n] = a * np.cos(np.pi * (2 * n + 1) * k / 16)
    return c


DCT_MATRIX = dct_matrix()


def dct_to_pixels(coefs):
    # inverse DCT: (h, w, 64) coefficients -> (h*8, w*8) pixels
    # only used to check that read_dct is correct
    h, w, _ = coefs.shape
    out = np.zeros((h * 8, w * 8))
    for i in range(h):
        for j in range(w):
            block = coefs[i, j].reshape(8, 8)
            out[i * 8:(i + 1) * 8, j * 8:(j + 1) * 8] = DCT_MATRIX.T @ block @ DCT_MATRIX + 128
    return np.clip(out, 0, 255)


def dct_mosaic(coefs):
    # puts the blocks next to each other so we can show them as one image
    # (h, w, 64) -> (h*8, w*8)
    h, w, _ = coefs.shape
    return coefs.reshape(h, w, 8, 8).transpose(0, 2, 1, 3).reshape(h * 8, w * 8)


def check_reconstruction(path):
    # rebuild the Y (brightness) channel from the DCT and compare it
    # with the Y channel of the normally decoded image
    # small error (around 1) = the DCT values are correct
    y, _, _ = read_dct(path)
    y_from_dct = dct_to_pixels(y)
    y_decoded = np.array(Image.open(path).convert("YCbCr"))[:, :, 0].astype(float)
    return np.abs(y_from_dct - y_decoded).mean()


def extract_split(jpeg_split_dir):
    # reads all jpegs of one split (train or test) in the original order
    files = sorted(jpeg_split_dir.rglob("*.jpg"), key=lambda p: int(p.stem))
    class_names = sorted(d.name for d in jpeg_split_dir.iterdir() if d.is_dir())

    ys, cbs, crs, labels = [], [], [], []
    for path in tqdm(files, desc=jpeg_split_dir.name):
        y, cb, cr = read_dct(path)
        ys.append(y)
        cbs.append(cb)
        crs.append(cr)
        labels.append(class_names.index(path.parent.name))

    return {
        "y": np.stack(ys),
        "cb": np.stack(cbs),
        "cr": np.stack(crs),
        "labels": np.array(labels, dtype=np.int64),
        "class_names": np.array(class_names),
    }


def build_dct_dataset(quality=config.JPEG_QUALITY, force=False):
    # creates data/cifar10_dct_q75/train.npz and test.npz
    # (and creates the jpeg data first if it doesn't exist)
    jpeg_dir = config.get_jpeg_dir(quality)
    if not jpeg_dir.exists():
        build_jpeg_dataset(quality)

    out_dir = config.get_dct_dir(quality)
    out_dir.mkdir(parents=True, exist_ok=True)

    for split in ["train", "test"]:
        out_file = out_dir / f"{split}.npz"
        if out_file.exists() and not force:
            print("already exists:", out_file)
            continue
        data = extract_split(jpeg_dir / split)
        np.savez(out_file, **data)
        print("saved:", out_file)

    # checks
    ok = True
    for split in ["train", "test"]:
        data = load_dct(split, quality)
        print(split, "y:", data["y"].shape, "cb:", data["cb"].shape, "cr:", data["cr"].shape)
        if len(data["labels"]) != config.EXPECTED_COUNTS[split]:
            ok = False

    first_jpeg = next((jpeg_dir / "train").rglob("*.jpg"))
    error = check_reconstruction(first_jpeg)
    print("reconstruction error (should be around 1):", round(error, 3))
    if error > 2:
        ok = False

    print("OK" if ok else "ERROR: check the shapes / error above")
    return out_dir


def load_dct(split, quality=config.JPEG_QUALITY):
    # for Student B: returns a dict with y, cb, cr, labels, class_names
    data = np.load(config.get_dct_dir(quality) / f"{split}.npz")
    return {key: data[key] for key in data.files}