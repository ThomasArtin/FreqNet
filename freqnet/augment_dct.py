import torch
import torch.nn.functional as F

# coefficients are stored in row order (index = 8 * vertical + horizontal),
# so odd index = odd horizontal frequency, which changes sign when the block is mirrored
FLIP_SIGNS = torch.where(torch.arange(64) % 2 == 1, -1.0, 1.0).view(1, 64, 1, 1)

_k = torch.arange(8).view(-1, 1)
_n = torch.arange(8).view(1, -1)
DCT_MATRIX = torch.cos(torch.pi * (2 * _n + 1) * _k / 16) * torch.where(_k == 0, (1 / 8) ** 0.5, (2 / 8) ** 0.5)


def flip_dct(blocks):
    return blocks.flip(-1) * FLIP_SIGNS.to(blocks.device)


def random_flip(y, cb, cr):
    flip = (torch.rand(len(y), device=y.device) < 0.5).view(-1, 1, 1, 1)
    return [torch.where(flip, flip_dct(x), x) for x in (y, cb, cr)]


def to_pixels(blocks):
    b, _, h, w = blocks.shape
    c = DCT_MATRIX.to(blocks.device)
    coefs = blocks.permute(0, 2, 3, 1).reshape(b, h, w, 8, 8)
    return (c.T @ coefs @ c).permute(0, 1, 3, 2, 4).reshape(b, h * 8, w * 8)


def to_dct(pixels):
    b, height, width = pixels.shape
    c = DCT_MATRIX.to(pixels.device)
    blocks = pixels.reshape(b, height // 8, 8, width // 8, 8).permute(0, 1, 3, 2, 4)
    return (c @ blocks @ c.T).reshape(b, height // 8, width // 8, 64).permute(0, 3, 1, 2).contiguous()


def shift_image(pixels, shifts, max_shift):
    _, height, width = pixels.shape
    padded = F.pad(pixels, (max_shift, max_shift, max_shift, max_shift))
    return torch.stack([
        padded[i, max_shift + dy:max_shift + dy + height, max_shift + dx:max_shift + dx + width]
        for i, (dy, dx) in enumerate(shifts.tolist())
    ])


def upsample(pixels):
    return pixels.repeat_interleave(2, dim=-2).repeat_interleave(2, dim=-1)


def downsample(pixels):
    return F.avg_pool2d(pixels.unsqueeze(1), 2).squeeze(1)


def requantize(blocks, table):
    step = table.to(blocks.device).view(1, 64, 1, 1)
    return torch.round(blocks / step) * step


# by default shifts are even so the half-resolution chroma moves by whole pixels too;
# with odd=True chroma is upsampled, shifted and averaged back down, like decoding and re-encoding the JPEG.
# quant_tables rounds the shifted coefficients back to the JPEG quantization grid, like the test images.
# padding with 0 is mid-grey because JPEG subtracts 128 before the DCT
def random_shift(y, cb, cr, max_shift=4, odd=False, quant_tables=None):
    if odd:
        shifts = torch.randint(-max_shift, max_shift + 1, (len(y), 2))
    else:
        shifts = torch.randint(-max_shift // 2, max_shift // 2 + 1, (len(y), 2)) * 2

    y = to_dct(shift_image(to_pixels(y), shifts, max_shift))
    if odd:
        cb = to_dct(downsample(shift_image(upsample(to_pixels(cb)), shifts, max_shift)))
        cr = to_dct(downsample(shift_image(upsample(to_pixels(cr)), shifts, max_shift)))
    else:
        cb = to_dct(shift_image(to_pixels(cb), shifts // 2, max_shift // 2))
        cr = to_dct(shift_image(to_pixels(cr), shifts // 2, max_shift // 2))

    if quant_tables is not None:
        luma_table, chroma_table = quant_tables
        y, cb, cr = requantize(y, luma_table), requantize(cb, chroma_table), requantize(cr, chroma_table)
    return [y, cb, cr]


# a stored coefficient q * k only says the original value was within half a quantization step of it
def dequant_noise(y, cb, cr, luma_table, chroma_table):
    luma_step = luma_table.to(y.device).view(1, 64, 1, 1)
    chroma_step = chroma_table.to(y.device).view(1, 64, 1, 1)
    return [
        y + (torch.rand_like(y) - 0.5) * luma_step,
        cb + (torch.rand_like(cb) - 0.5) * chroma_step,
        cr + (torch.rand_like(cr) - 0.5) * chroma_step,
    ]
