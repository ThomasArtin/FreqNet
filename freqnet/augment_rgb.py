import torch
import torch.nn.functional as F


def random_flip(images):
    flip = (torch.rand(len(images), device=images.device) < 0.5).view(-1, 1, 1, 1)
    return [torch.where(flip, images.flip(-1), images)]


# the standard CIFAR random crop: pad by max_shift and crop back to the original size;
# padding with 0 after normalization is the mean color
def random_shift(images, max_shift=4):
    _, _, height, width = images.shape
    padded = F.pad(images, (max_shift, max_shift, max_shift, max_shift))
    shifts = torch.randint(-max_shift, max_shift + 1, (len(images), 2))
    return [torch.stack([
        padded[i, :, max_shift + dy:max_shift + dy + height, max_shift + dx:max_shift + dx + width]
        for i, (dy, dx) in enumerate(shifts.tolist())
    ])]
