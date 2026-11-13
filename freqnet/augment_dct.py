import torch

# coefficients are stored in row order (index = 8 * vertical + horizontal),
# so odd index = odd horizontal frequency, which changes sign when the block is mirrored
FLIP_SIGNS = torch.where(torch.arange(64) % 2 == 1, -1.0, 1.0).view(1, 64, 1, 1)


def flip_dct(blocks):
    return blocks.flip(-1) * FLIP_SIGNS.to(blocks.device)


def random_flip(y, cb, cr):
    flip = (torch.rand(len(y), device=y.device) < 0.5).view(-1, 1, 1, 1)
    return [torch.where(flip, flip_dct(x), x) for x in (y, cb, cr)]


# the box is placed on the chroma block grid (16x16 pixels for 4:2:0) so luma and chroma
# are cut at the same place and the result equals CutMix done on the decoded images
def block_cutmix(y, cb, cr, labels, prob=0.5):
    if torch.rand(()) >= prob:
        return [y, cb, cr], labels, 1.0

    rows, cols = cb.shape[-2:]
    scale = y.shape[-1] // cols
    while True:
        h = torch.randint(1, rows + 1, ()).item()
        w = torch.randint(1, cols + 1, ()).item()
        if h * w < rows * cols:
            break
    top = torch.randint(0, rows - h + 1, ()).item()
    left = torch.randint(0, cols - w + 1, ()).item()

    perm = torch.randperm(len(y), device=y.device)
    y, cb, cr = y.clone(), cb.clone(), cr.clone()
    for x in (cb, cr):
        x[..., top:top + h, left:left + w] = x[perm][..., top:top + h, left:left + w]
    y[..., top * scale:(top + h) * scale, left * scale:(left + w) * scale] = \
        y[perm][..., top * scale:(top + h) * scale, left * scale:(left + w) * scale]

    lam = 1 - h * w / (rows * cols)
    return [y, cb, cr], labels[perm], lam
