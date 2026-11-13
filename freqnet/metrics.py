import statistics
import time

import torch
from tqdm.auto import tqdm

from .train import get_device


def predict(model, loader, device=None):
    device = device or get_device()
    model.to(device).eval()
    logits, labels = [], []

    with torch.no_grad():
        for *inputs, batch_labels in tqdm(loader, desc="test", leave=False):
            logits.append(model(*[x.to(device) for x in inputs]).cpu())
            labels.append(batch_labels)

    return torch.cat(logits), torch.cat(labels)


def accuracy(logits, labels, top=1):
    top_preds = logits.topk(top, dim=1).indices
    return (top_preds == labels.unsqueeze(1)).any(dim=1).float().mean().item()


def confusion_matrix(logits, labels, num_classes=10):
    preds = logits.argmax(dim=1)
    counts = torch.bincount(labels * num_classes + preds, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def per_class_accuracy(matrix):
    return (matrix.diag() / matrix.sum(dim=1)).tolist()


def decode_time(read_fn, paths, repeats=5):
    runs = []
    for _ in range(repeats):
        start = time.perf_counter()
        for path in paths:
            read_fn(path)
        runs.append((time.perf_counter() - start) / len(paths))
    return statistics.median(runs)


def inference_time(model, inputs, device="cpu", repeats=50, warmup=5):
    device = torch.device(device)
    model.to(device).eval()
    inputs = [x.to(device) for x in inputs]
    times = []

    with torch.no_grad():
        for i in range(warmup + repeats):
            start = time.perf_counter()
            model(*inputs)
            if device.type == "cuda":
                torch.cuda.synchronize()
            if i >= warmup:
                times.append(time.perf_counter() - start)

    return statistics.median(times) / len(inputs[0])
