"""Inference pipeline and visualisation helpers for the FreqNet demo."""

import base64
import io
import json
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import jpeglib
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "freqnet" / "load_data"))

from freqnet import CIFARResNet, DCTLateConcatResNet
from dct_utils import dct_mosaic, dct_to_pixels, read_dct

DEFAULT_INFO = ROOT / "demo" / "model_info.json"
DEFAULT_MEAN = [0.4912, 0.4821, 0.4465]
DEFAULT_STD = [0.2451, 0.2427, 0.2605]

CHECKPOINT_FILES = {
    "rgb": "resnet56_rgb_60.pt",
    "dct": "dct_late_concat_shift_60.pt",
}


def find_model_info():
    for candidate in (
        ROOT / "model_info.json",
        ROOT.parent / "model_info.json",
        ROOT / "demo" / "model_info.json",
        ROOT.parent / "checkpoints" / "model_info.json",
    ):
        if candidate.is_file():
            return candidate.resolve()
    return DEFAULT_INFO


def find_checkpoint(kind, value=None):
    """Find a demo checkpoint in the worktree or the shared FreqNet root."""
    name = CHECKPOINT_FILES[kind]
    candidates = []
    if value:
        path = Path(value).expanduser()
        candidates.append(path)
        if path.is_dir():
            candidates.append(path / name)
    candidates.extend([
        ROOT / "checkpoints" / name,
        ROOT.parent / "checkpoints" / name,
        ROOT / "demo" / "checkpoints" / name,
        ROOT / name,
        ROOT.parent / name,
    ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    if value:
        return Path(value).expanduser().resolve()
    return (ROOT / "checkpoints" / name).resolve()


def find_jpeg_dir(value=None):
    candidates = []
    if value:
        path = Path(value).expanduser().resolve()
        candidates.append(path)
        candidates.append(path / "cifar10_jpeg_q75")
    candidates.extend([
        ROOT / "data" / "cifar10_jpeg_q75",
        ROOT.parent / "data" / "cifar10_jpeg_q75",
    ])
    for path in candidates:
        if (path / "test").is_dir():
            return path.resolve()
    raise FileNotFoundError(
        "could not find a JPEG dataset; point the demo at cifar10_jpeg_q75"
    )


def state_dict_from_file(path, device):
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    return checkpoint


def load_models(rgb_path, dct_path, device):
    rgb = CIFARResNet(depth=56)
    rgb.load_state_dict(state_dict_from_file(rgb_path, device))
    rgb.to(device).eval()

    dct = DCTLateConcatResNet()
    dct.load_state_dict(state_dict_from_file(dct_path, device))
    dct.to(device).eval()
    return rgb, dct


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def median_ms(fn, repeats=3):
    values = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        values.append((time.perf_counter() - started) * 1000)
    return statistics.median(values)


def median_gpu_ms(fn, device, repeats=5):
    values = []
    with torch.inference_mode():
        for _ in range(repeats):
            started = time.perf_counter()
            fn()
            synchronize(device)
            values.append((time.perf_counter() - started) * 1000)
    return statistics.median(values)


def png_uri(array, scale=8, mode=None):
    image = Image.fromarray(np.asarray(array))
    if mode is not None:
        image = image.convert(mode)
    if scale > 1:
        image = image.resize(
            (image.width * scale, image.height * scale), Image.NEAREST
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def heatmap_uri(blocks, scale=8):
    from matplotlib import colormaps

    mosaic = dct_mosaic(blocks)
    values = np.log1p(np.abs(mosaic.astype(np.float32)))
    maximum = float(values.max())
    normalized = values / maximum if maximum > 0 else values
    rgba = colormaps["viridis"](normalized)
    rgb = np.round(rgba[:, :, :3] * 255).astype(np.uint8)
    return png_uri(rgb, scale=scale)


def top5(logits, classes):
    probabilities = torch.softmax(logits.detach(), dim=1)[0].cpu().numpy()
    order = np.argsort(-probabilities)[:5]
    return {
        "predicted": str(classes[int(probabilities.argmax())]),
        "confidence": float(probabilities.max()),
        "top5": [
            {"class": str(classes[int(index)]), "prob": float(probabilities[index])}
            for index in order
        ],
    }


def encode_rgb(pixels, mean, std, device):
    tensor = torch.from_numpy(np.asarray(pixels)).permute(2, 0, 1).float()
    tensor = tensor.unsqueeze(0) / 255.0
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return ((tensor - mean_t) / std_t).to(device)


def blocks_to_tensor(blocks, device):
    tensor = torch.from_numpy(np.asarray(blocks)).permute(2, 0, 1).float()
    return tensor.unsqueeze(0).to(device)


class DatasetIndex:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir).resolve()
        test_dir = self.data_dir / "test"
        if not test_dir.is_dir():
            raise ValueError(f"missing test folder: {test_dir}")
        self.classes = sorted(
            path.name for path in test_dir.iterdir() if path.is_dir()
        )
        if not self.classes:
            raise ValueError(f"no class folders under {test_dir}")
        def stem_key(path):
            try:
                return (0, int(path.stem))
            except ValueError:
                return (1, path.name)

        files = sorted(test_dir.rglob("*.jpg"), key=stem_key)
        if not files:
            files = sorted(test_dir.rglob("*.jpeg"), key=stem_key)
        if not files:
            raise ValueError(f"no JPEG test images under {test_dir}")
        self.files = files
        self.labels = [path.parent.name for path in files]

    def relative(self, path):
        return Path(path).resolve().relative_to(self.data_dir).as_posix()

    def resolve(self, relative):
        path = (self.data_dir / relative).resolve()
        if path != self.data_dir and self.data_dir not in path.parents:
            raise ValueError("image path is outside the dataset")
        if path.suffix.lower() not in {".jpg", ".jpeg"}:
            raise ValueError("only JPEG images are supported")
        if not path.exists():
            raise FileNotFoundError(relative)
        return path

    def info(self):
        return {
            "path": str(self.data_dir),
            "test_count": len(self.files),
            "classes": self.classes,
        }


class DemoState:
    def __init__(self, info_path=None):
        self.lock = threading.Lock()
        self.info_path = Path(info_path) if info_path else find_model_info()
        self.device = torch.device("cpu")
        self.rgb_model = None
        self.dct_model = None
        self.rgb_path = None
        self.dct_path = None
        self.index = None
        self.mean = list(DEFAULT_MEAN)
        self.std = list(DEFAULT_STD)
        self.info = {}
        self.error = None

    def metadata(self):
        if self.info_path.exists():
            try:
                return json.loads(self.info_path.read_text())
            except (OSError, json.JSONDecodeError):
                return {}
        return {}

    def configure(self, rgb_path, dct_path, data_dir, device="cpu"):
        rgb_path = Path(rgb_path).expanduser().resolve()
        dct_path = Path(dct_path).expanduser().resolve()
        if not rgb_path.exists():
            raise FileNotFoundError(f"RGB checkpoint not found: {rgb_path}")
        if not dct_path.exists():
            raise FileNotFoundError(f"DCT checkpoint not found: {dct_path}")

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS is not available on this machine")
        device = torch.device(device)
        index = DatasetIndex(find_jpeg_dir(data_dir))

        with self.lock:
            rgb_model, dct_model = load_models(rgb_path, dct_path, device)
            info = self.metadata()
            mean = info.get("normalization", {}).get("mean", DEFAULT_MEAN)
            std = info.get("normalization", {}).get("std", DEFAULT_STD)

            with torch.inference_mode():
                dummy_rgb = torch.zeros(1, 3, 32, 32, device=device)
                dummy_y = torch.zeros(1, 64, 4, 4, device=device)
                dummy_c = torch.zeros(1, 64, 2, 2, device=device)
                for _ in range(3):
                    rgb_model(dummy_rgb)
                    dct_model(dummy_y, dummy_c, dummy_c)
            synchronize(device)

            self.rgb_model = rgb_model
            self.dct_model = dct_model
            self.rgb_path = rgb_path
            self.dct_path = dct_path
            self.device = device
            self.index = index
            self.mean = list(mean)
            self.std = list(std)
            self.info = info
            self.error = None
        return self.status()

    def ready(self):
        return (
            self.rgb_model is not None
            and self.dct_model is not None
            and self.index is not None
        )

    def status(self):
        info = self.info or self.metadata()

        def model_status(name, path, model):
            entry = info.get(name, {}) if path else {}
            keeps = {
                "checkpoint": str(path) if path else None,
                "loaded": model is not None,
                "top1": entry.get("top1"),
                "top5": entry.get("top5"),
                "params": entry.get("params"),
                "epochs": entry.get("epochs"),
            }
            if entry.get("checkpoint") and path:
                try:
                    if Path(entry["checkpoint"]).name != Path(path).name:
                        keeps["top1"] = None
                        keeps["top5"] = None
                except OSError:
                    pass
            return keeps

        return {
            "ready": self.ready(),
            "error": self.error,
            "device": str(self.device),
            "rgb": model_status("rgb", self.rgb_path, self.rgb_model),
            "dct": model_status("dct", self.dct_path, self.dct_model),
            "dataset": self.index.info() if self.index else None,
            "normalization": {"mean": self.mean, "std": self.std},
        }

    def image_url(self, path):
        from urllib.parse import quote

        return "/api/image?path=" + quote(self.index.relative(path))

    def random_item(self, class_name=None):
        if class_name:
            candidates = [
                (path, label)
                for path, label in zip(self.index.files, self.index.labels)
                if label == class_name
            ]
            if not candidates:
                raise ValueError(f"unknown class: {class_name}")
        else:
            candidates = list(zip(self.index.files, self.index.labels))
        import random as random_module

        return random_module.choice(candidates)

    def predict_path(self, path):
        if not self.ready():
            raise RuntimeError("models are not loaded")
        path = self.index.resolve(self.index.relative(Path(path))) if not Path(
            path
        ).is_absolute() else Path(path)
        return self.predict_file(path)

    def predict_file(self, path):
        if not self.ready():
            raise RuntimeError("models are not loaded")
        path = self.index.resolve(self.index.relative(path))
        true_label = path.parent.name

        decode_rgb_ms = median_ms(
            lambda: jpeglib.read_spatial(str(path)).spatial, repeats=3
        )
        pixels = jpeglib.read_spatial(str(path)).spatial
        decode_dct_ms = median_ms(lambda: read_dct(path), repeats=3)
        y, cb, cr = read_dct(path)

        if pixels.shape != (32, 32, 3):
            raise ValueError(
                f"expected a 32x32 RGB JPEG, got {pixels.shape}; "
                "this demo uses CIFAR-10 test images"
            )
        if y.shape != (4, 4, 64) or cb.shape != (2, 2, 64):
            raise ValueError(
                f"unexpected DCT shapes {y.shape} / {cb.shape}; "
                "this demo uses 4:2:0 CIFAR-10 JPEGs"
            )

        rgb_input = encode_rgb(pixels, self.mean, self.std, self.device)
        dct_inputs = (
            blocks_to_tensor(y, self.device),
            blocks_to_tensor(cb, self.device),
            blocks_to_tensor(cr, self.device),
        )

        rgb_infer_ms = median_gpu_ms(
            lambda: self.rgb_model(rgb_input), self.device, repeats=5
        )
        dct_infer_ms = median_gpu_ms(
            lambda: self.dct_model(*dct_inputs), self.device, repeats=5
        )

        def run_rgb():
            with torch.inference_mode():
                return self.rgb_model(rgb_input)

        def run_dct():
            with torch.inference_mode():
                return self.dct_model(*dct_inputs)

        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=2) as executor:
            rgb_future = executor.submit(run_rgb)
            dct_future = executor.submit(run_dct)
            rgb_logits = rgb_future.result()
            dct_logits = dct_future.result()
        synchronize(self.device)
        parallel_ms = (time.perf_counter() - started) * 1000

        rgb_result = top5(rgb_logits, self.index.classes)
        dct_result = top5(dct_logits, self.index.classes)
        rgb_result["correct"] = rgb_result["predicted"] == true_label
        dct_result["correct"] = dct_result["predicted"] == true_label

        rgb_result.update(
            {
                "decode_ms": decode_rgb_ms,
                "inference_ms": rgb_infer_ms,
                "end_to_end_ms": decode_rgb_ms + rgb_infer_ms,
                "decoded_image": png_uri(pixels, scale=8),
                "shape": [3, 32, 32],
            }
        )
        dct_result.update(
            {
                "decode_ms": decode_dct_ms,
                "inference_ms": dct_infer_ms,
                "end_to_end_ms": decode_dct_ms + dct_infer_ms,
                "y_shape": [64, 4, 4],
                "cbcr_shape": [64, 2, 2],
                "y_heatmap": heatmap_uri(y, scale=8),
                "cb_heatmap": heatmap_uri(cb, scale=8),
                "cr_heatmap": heatmap_uri(cr, scale=8),
                "y_reconstructed": png_uri(
                    np.clip(dct_to_pixels(y), 0, 255).astype(np.uint8),
                    scale=8,
                    mode="L",
                ),
            }
        )

        rgb_end = decode_rgb_ms + rgb_infer_ms
        dct_end = decode_dct_ms + dct_infer_ms
        return {
            "image": {
                "path": self.index.relative(path),
                "url": self.image_url(path),
                "true_label": true_label,
                "width": 32,
                "height": 32,
            },
            "rgb": rgb_result,
            "dct": dct_result,
            "timing": {
                "parallel_inference_ms": parallel_ms,
                "speedup": rgb_end / dct_end if dct_end > 0 else None,
                "device": str(self.device),
            },
        }


STATE = DemoState()
