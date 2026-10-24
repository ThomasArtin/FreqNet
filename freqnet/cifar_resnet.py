import torch.nn as nn

from .layers import ResidualBlock, conv3x3


class CIFARResNet(nn.Module):
    """CIFAR-10 ResNet (He et al., 2016). depth must be 6n+2, e.g. 20, 32, 44, 56."""

    def __init__(self, depth=56, width=1.0, num_classes=10):
        super().__init__()
        blocks_per_stage = (depth - 2) // 6
        channels = [int(16 * width), int(32 * width), int(64 * width)]

        self.stem = nn.Sequential(
            conv3x3(3, channels[0]),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True),
        )

        blocks = []
        in_channels = channels[0]
        for stage, out_channels in enumerate(channels):
            stride = 1 if stage == 0 else 2
            blocks.append(ResidualBlock(in_channels, out_channels, stride=stride))
            blocks += [ResidualBlock(out_channels, out_channels) for _ in range(blocks_per_stage - 1)]
            in_channels = out_channels

        self.stages = nn.Sequential(*blocks)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(channels[-1], num_classes)

    def forward(self, images):
        features = self.stages(self.stem(images))
        return self.classifier(self.global_pool(features).flatten(1))
