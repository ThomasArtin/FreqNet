from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_rgb_split(split_dir):
    split_dir = Path(split_dir)
    files = sorted(split_dir.rglob("*.jpg"), key=lambda p: int(p.stem))
    class_names = sorted(d.name for d in split_dir.iterdir() if d.is_dir())

    images, labels = [], []
    for path in files:
        image = Image.open(path).convert("RGB")
        images.append(torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255)
        labels.append(class_names.index(path.parent.name))

    return torch.stack(images), torch.tensor(labels), class_names


class HorizontalFlip(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        if torch.rand(1).item() < 0.5:
            image = image.flip(-1)
        return image, label
