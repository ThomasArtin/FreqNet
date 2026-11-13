import torch

# coefficients are stored in row order (index = 8 * vertical + horizontal),
# so odd index = odd horizontal frequency, which changes sign when the block is mirrored
FLIP_SIGNS = torch.where(torch.arange(64) % 2 == 1, -1.0, 1.0).view(1, 64, 1, 1)


def flip_dct(blocks):
    return blocks.flip(-1) * FLIP_SIGNS.to(blocks.device)


def random_flip(y, cb, cr):
    flip = (torch.rand(len(y), device=y.device) < 0.5).view(-1, 1, 1, 1)
    return [torch.where(flip, flip_dct(x), x) for x in (y, cb, cr)]
