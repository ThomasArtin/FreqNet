import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from tqdm.auto import tqdm

from . import augment_dct, augment_rgb

SEED = 42


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_channels_first(blocks):
    return torch.from_numpy(blocks).permute(0, 3, 1, 2).float()


def dct_dataset(data):
    return TensorDataset(
        to_channels_first(data["y"]),
        to_channels_first(data["cb"]),
        to_channels_first(data["cr"]),
        torch.from_numpy(data["labels"]),
    )


def rgb_dataset(data, mean, std):
    images = torch.from_numpy(data["images"]).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    return TensorDataset((images - mean) / std, torch.from_numpy(data["labels"]))


# 45k/5k train/val split of the 50k training set, following He et al. 2016;
# the 10k test set is kept untouched for the final numbers
def split_train_val(dataset, val_size=5000, seed=SEED):
    generator = torch.Generator().manual_seed(seed)
    return random_split(dataset, [len(dataset) - val_size, val_size], generator=generator)


def make_loaders(train_set, val_set, test_set, batch_size=128, seed=SEED):
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_set, batch_size=batch_size)
    test_loader = DataLoader(test_set, batch_size=batch_size)
    return train_loader, val_loader, test_loader


def run_epoch(model, loader, loss_fn, device, optimizer=None, augment=False, shift=False, shift_options=None,
              quant_tables=None, desc=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for *inputs, labels in tqdm(loader, desc=desc, leave=False):
            inputs = [x.to(device) for x in inputs]
            labels = labels.to(device)
            if training and augment:
                flip = augment_dct.random_flip if len(inputs) == 3 else augment_rgb.random_flip
                inputs = flip(*inputs)
            if training and shift:
                random_shift = augment_dct.random_shift if len(inputs) == 3 else augment_rgb.random_shift
                inputs = random_shift(*inputs, **(shift_options or {}))
            if training and quant_tables is not None:
                inputs = augment_dct.dequant_noise(*inputs, *quant_tables)

            logits = model(*inputs)
            loss = loss_fn(logits, labels)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += len(labels)

    return total_loss / count, correct / count


def evaluate(model, loader, device=None):
    device = device or get_device()
    model.to(device)
    return run_epoch(model, loader, nn.CrossEntropyLoss(), device, desc="test")


def train(model, train_loader, val_loader, epochs=30, lr=0.1, momentum=0.9, weight_decay=5e-4, augment=False,
          shift=False, shift_options=None, quant_tables=None, device=None):
    device = device or get_device()
    model.to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, device, optimizer, augment, shift,
                                          shift_options, quant_tables, desc=f"epoch {epoch} train")
        val_loss, val_acc = run_epoch(model, val_loader, loss_fn, device, desc=f"epoch {epoch} val")
        scheduler.step()

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        })
        print(f"epoch {epoch:2d}  train loss {train_loss:.3f} acc {train_acc:.3f}  "
              f"val loss {val_loss:.3f} acc {val_acc:.3f}")

    return history
