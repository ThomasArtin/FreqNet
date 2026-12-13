#!/usr/bin/env python3
"""Retrain the two final FreqNet models with the report recipe.

Examples:
    python demo/train_models.py --model rgb --epochs 60 --device mps
    python demo/train_models.py --model dct --epochs 60 --device mps
    python demo/train_models.py --model both --epochs 60 --device mps
    python demo/train_models.py --model rgb --eval-only

The checkpoints are written to demo/checkpoints/ and the measured test
metrics to demo/model_info.json. Training is resumable with --resume.
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "freqnet" / "load_data"))

import config
from data_utils import load_rgb
from dct_utils import load_dct
from freqnet import CIFARResNet, DCTLateConcatResNet
from freqnet.metrics import accuracy, confusion_matrix, per_class_accuracy, predict
from freqnet.train import (
    SEED,
    dct_dataset,
    get_device,
    make_loaders,
    rgb_dataset,
    run_epoch,
    set_seed,
    split_train_val,
)

FILENAMES = {
    "rgb": "resnet56_rgb_{epochs}.pt",
    "dct": "dct_late_concat_shift_{epochs}.pt",
}


def find_jpeg_dir(value):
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
        if (path / "train").is_dir() and (path / "test").is_dir():
            return path
    raise FileNotFoundError(
        "could not find a JPEG dataset; pass --data pointing at cifar10_jpeg_q75"
    )


def resolve_device(value):
    if value == "auto":
        return get_device()
    return torch.device(value)


def rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.backends.mps.is_available():
        try:
            state["mps"] = torch.mps.get_rng_state()
        except Exception:
            pass
    return state


def restore_rng(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch_state = state["torch"]
    if torch.is_tensor(torch_state):
        torch_state = torch_state.cpu()
    torch.set_rng_state(torch_state)
    if "mps" in state:
        try:
            torch.mps.set_rng_state(state["mps"])
        except Exception:
            pass


def cpu_state_dict(model):
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


def load_state_dict(path, device):
    checkpoint = torch.load(path, map_location=device)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return {"model": checkpoint["state_dict"]}
    return {"model": checkpoint}


def train_one(name, model, loaders, args, device, out_dir, info_path, classes):
    train_loader, val_loader, test_loader = loaders
    last_path = out_dir / f"{name}_last.pt"
    final_path = out_dir / FILENAMES[name].format(epochs=args.epochs)

    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    loss_fn = nn.CrossEntropyLoss()

    start_epoch = 0
    history = []
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        for optimizer_state in optimizer.state.values():
            for key, value in optimizer_state.items():
                if torch.is_tensor(value):
                    optimizer_state[key] = value.to(device)
        scheduler.load_state_dict(state["scheduler"])
        start_epoch = state["epoch"]
        history = state.get("history", [])
        restore_rng(state.get("rng"))
        print(f"[{name}] resumed from epoch {start_epoch}", flush=True)

    model.to(device)
    started = time.time()

    for epoch in range(start_epoch + 1, args.epochs + 1):
        epoch_started = time.time()
        train_loss, train_acc = run_epoch(
            model,
            train_loader,
            loss_fn,
            device,
            optimizer,
            augment=True,
            shift=True,
            desc=f"{name} {epoch:02d} train",
        )
        val_loss, val_acc = run_epoch(
            model,
            val_loader,
            loss_fn,
            device,
            desc=f"{name} {epoch:02d} val",
        )
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "seconds": time.time() - epoch_started,
            }
        )
        torch.save(
            {
                "model": cpu_state_dict(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch,
                "history": history,
                "rng": rng_state(),
                "config": vars(args),
            },
            last_path,
        )
        elapsed = time.time() - started
        done = epoch - start_epoch
        remaining = elapsed / done * (args.epochs - epoch)
        print(
            f"[{name}] epoch {epoch:02d}/{args.epochs} "
            f"train {train_loss:.3f}/{train_acc:.3f} "
            f"val {val_loss:.3f}/{val_acc:.3f} "
            f"({history[-1]['seconds']:.1f}s, eta {remaining / 60:.1f} min)",
            flush=True,
        )

    train_seconds = time.time() - started
    torch.save(cpu_state_dict(model), final_path)
    print(f"[{name}] saved {final_path}", flush=True)

    eval_started = time.time()
    logits, labels = predict(model, test_loader, device=device)
    top1 = accuracy(logits, labels)
    top5 = accuracy(logits, labels, top=5)
    eval_seconds = time.time() - eval_started
    matrix = confusion_matrix(logits, labels)
    per_class = {
        class_name: float(value)
        for class_name, value in zip(classes, per_class_accuracy(matrix))
    }
    print(
        f"[{name}] test top-1 {top1 * 100:.2f}%  top-5 {top5 * 100:.2f}% "
        f"({eval_seconds:.1f}s)",
        flush=True,
    )

    info = {}
    if info_path.exists():
        info = json.loads(info_path.read_text())
    info[name] = {
        "checkpoint": str(final_path),
        "epochs": args.epochs,
        "top1": top1,
        "top5": top5,
        "per_class": per_class,
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "train_seconds": train_seconds,
        "eval_seconds": eval_seconds,
        "device": str(device),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "history": history,
    }
    info.setdefault("classes", classes)
    info["dataset"] = str(args.data_dir)
    info["normalization"] = {
        "mean": args.mean,
        "std": args.std,
    }
    info["note"] = "Locally retrained with the 60-epoch report recipe on MPS."
    info_path.parent.mkdir(parents=True, exist_ok=True)
    info_path.write_text(json.dumps(info, indent=2))
    print(f"[{name}] wrote {info_path}", flush=True)
    return info[name]


def evaluate_only(name, model, loaders, args, device, out_dir, info_path):
    final_path = out_dir / FILENAMES[name].format(epochs=args.epochs)
    if not final_path.exists():
        raise FileNotFoundError(final_path)
    state = load_state_dict(final_path, device)
    model.load_state_dict(state["model"])
    model.to(device)
    test_loader = loaders[2]
    logits, labels = predict(model, test_loader, device=device)
    top1 = accuracy(logits, labels)
    top5 = accuracy(logits, labels, top=5)
    print(f"[{name}] test top-1 {top1 * 100:.2f}%  top-5 {top5 * 100:.2f}%")
    return top1, top5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["rgb", "dct", "both"], default="both")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data", default=None)
    parser.add_argument("--out", default=str(ROOT / "demo" / "checkpoints"))
    parser.add_argument("--info", default=str(ROOT / "demo" / "model_info.json"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    data_dir = find_jpeg_dir(args.data)
    config.DATA_DIR = data_dir.parent
    args.data_dir = data_dir
    out_dir = Path(args.out).expanduser().resolve()
    info_path = Path(args.info).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    info_path.parent.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    print(f"data: {data_dir}", flush=True)
    print(f"device: {device}", flush=True)
    print(f"output: {out_dir}", flush=True)

    print("loading JPEG train/test and DCT train/test...", flush=True)
    rgb_train = load_rgb("train")
    rgb_test = load_rgb("test")
    dct_train = load_dct("train")
    dct_test = load_dct("test")
    classes = list(rgb_test["class_names"])
    print(f"classes: {classes}", flush=True)

    indices = split_train_val(range(len(rgb_train["labels"])))[0].indices
    training_images = rgb_train["images"][indices]
    mean = training_images.mean(axis=(0, 1, 2), dtype=np.float64) / 255
    std = training_images.std(axis=(0, 1, 2), dtype=np.float64) / 255
    args.mean = mean.tolist()
    args.std = std.tolist()
    print(f"mean: {np.round(mean, 4).tolist()}", flush=True)
    print(f"std:  {np.round(std, 4).tolist()}", flush=True)

    if args.model in ("rgb", "both"):
        set_seed(SEED)
        rgb_train_set, rgb_val_set = split_train_val(
            rgb_dataset(rgb_train, mean, std)
        )
        rgb_test_set = rgb_dataset(rgb_test, mean, std)
        rgb_loaders = make_loaders(
            rgb_train_set, rgb_val_set, rgb_test_set, batch_size=args.batch_size
        )
        rgb_model = CIFARResNet(depth=56)
        if args.eval_only:
            evaluate_only("rgb", rgb_model, rgb_loaders, args, device, out_dir, info_path)
        else:
            train_one("rgb", rgb_model, rgb_loaders, args, device, out_dir, info_path, classes)
        del rgb_model

    if args.model in ("dct", "both"):
        set_seed(SEED)
        dct_train_set, dct_val_set = split_train_val(dct_dataset(dct_train))
        dct_test_set = dct_dataset(dct_test)
        dct_loaders = make_loaders(
            dct_train_set, dct_val_set, dct_test_set, batch_size=args.batch_size
        )
        dct_model = DCTLateConcatResNet()
        if args.eval_only:
            evaluate_only("dct", dct_model, dct_loaders, args, device, out_dir, info_path)
        else:
            train_one("dct", dct_model, dct_loaders, args, device, out_dir, info_path, classes)
        del dct_model

    if torch.backends.mps.is_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
