import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import ResidualBlock, conv3x3
from .zigzag import ZIGZAG


class DCTLateConcatResNet(nn.Module):
    """
    luma: (B, 64, 4, 4) DCT blocks.
    chroma_blue / chroma_red: (B, 64, 2, 2) for 4:2:0, or (B, 64, 4, 4) for 4:4:4.
    Channel axis holds the 64 coefficients in row order, as stored by dct_utils.read_dct.

    num_coefficients=64 uses all of them. A smaller value keeps only the first
    num_coefficients in zigzag order (the lowest frequencies), for the band ablation.
    """

    def __init__(self, num_classes=10, width=1.0, num_coefficients=64):
        super().__init__()
        luma_channels = int(64 * width)
        chroma_channels = int(48 * width)
        wide_channels = int(128 * width)

        # row-order indices of the coefficients we keep; not saved with the weights
        self.num_coefficients = num_coefficients
        self.register_buffer("keep", torch.tensor(ZIGZAG[:num_coefficients]), persistent=False)

        self.luma_norm = nn.BatchNorm2d(num_coefficients)
        self.chroma_norm = nn.BatchNorm2d(num_coefficients)

        self.luma_path = nn.Sequential(
            conv3x3(num_coefficients, luma_channels),
            nn.BatchNorm2d(luma_channels),
            nn.ReLU(inplace=True),
            conv3x3(luma_channels, luma_channels),
            nn.BatchNorm2d(luma_channels),
            nn.ReLU(inplace=True),
            ResidualBlock(luma_channels, luma_channels),
        )

        self.chroma_path = nn.Sequential(
            conv3x3(num_coefficients, chroma_channels),
            nn.BatchNorm2d(chroma_channels),
            nn.ReLU(inplace=True),
        )

        self.merge = nn.Sequential(
            nn.Conv2d(luma_channels + 2 * chroma_channels, luma_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(luma_channels),
            nn.ReLU(inplace=True),
        )

        self.post_merge = nn.Sequential(
            ResidualBlock(luma_channels, luma_channels),
            ResidualBlock(luma_channels, wide_channels, stride=2),
            ResidualBlock(wide_channels, wide_channels),
        )

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(wide_channels, num_classes)

    def forward(self, luma, chroma_blue, chroma_red):
        if self.num_coefficients < 64:
            luma, chroma_blue, chroma_red = (x[:, self.keep] for x in (luma, chroma_blue, chroma_red))

        chroma_size = luma.shape[-2:]
        chroma_blue = F.interpolate(self.chroma_norm(chroma_blue), size=chroma_size, mode="nearest")
        chroma_red = F.interpolate(self.chroma_norm(chroma_red), size=chroma_size, mode="nearest")

        features = torch.cat([
            self.luma_path(self.luma_norm(luma)),
            self.chroma_path(chroma_blue),
            self.chroma_path(chroma_red),
        ], dim=1)

        features = self.post_merge(self.merge(features))
        return self.classifier(self.global_pool(features).flatten(1))
