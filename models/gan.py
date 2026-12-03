"""GAN components for paired image reconstruction."""

import torch
import torch.nn as nn


class PatchDiscriminator(nn.Module):
    """Conditional PatchGAN discriminator."""

    def __init__(self, in_channels=3, base_channels=64):
        super().__init__()

        def conv_block(in_c, out_c, stride=2, normalize=True):
            layers = [
                nn.Conv2d(in_c, out_c, kernel_size=4, stride=stride, padding=1)
            ]
            if normalize:
                layers.append(nn.BatchNorm2d(out_c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *conv_block(in_channels * 2, base_channels, normalize=False),
            *conv_block(base_channels, base_channels * 2),
            *conv_block(base_channels * 2, base_channels * 4),
            *conv_block(base_channels * 4, base_channels * 8, stride=1),
            nn.Conv2d(base_channels * 8, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, degraded, candidate):
        return self.model(torch.cat([degraded, candidate], dim=1))
