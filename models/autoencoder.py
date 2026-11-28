import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Autoencoder(nn.Module):
    """
    Convolutional autoencoder without skip connections.

    Input shape:
        (batch, 3, height, width)

    Output shape:
        (batch, 3, height, width)
    """

    def __init__(
        self,
        in_channels=3,
        out_channels=3,
        base_channels=32,
    ):
        super().__init__()

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4

        # Encoder
        self.encoder1 = DoubleConv(in_channels, c1)
        self.encoder2 = DoubleConv(c1, c2)
        self.encoder3 = DoubleConv(c2, c3)

        self.pool = nn.MaxPool2d(kernel_size=2)

        # Bottleneck
        self.bottleneck = DoubleConv(c3, c3 * 2)

        # Decoder
        self.decoder3 = DoubleConv(c3 * 2, c3)
        self.decoder2 = DoubleConv(c3, c2)
        self.decoder1 = DoubleConv(c2, c1)

        self.output_layer = nn.Conv2d(
            c1,
            out_channels,
            kernel_size=1,
        )

    def forward(self, x):
        original_size = x.shape[-2:]

        # Encoder
        x = self.encoder1(x)
        size1 = x.shape[-2:]

        x = self.pool(x)
        x = self.encoder2(x)
        size2 = x.shape[-2:]

        x = self.pool(x)
        x = self.encoder3(x)
        size3 = x.shape[-2:]

        # Bottleneck
        x = self.pool(x)
        x = self.bottleneck(x)

        # Decoder
        x = F.interpolate(
            x,
            size=size3,
            mode="bilinear",
            align_corners=False,
        )
        x = self.decoder3(x)

        x = F.interpolate(
            x,
            size=size2,
            mode="bilinear",
            align_corners=False,
        )
        x = self.decoder2(x)

        x = F.interpolate(
            x,
            size=size1,
            mode="bilinear",
            align_corners=False,
        )
        x = self.decoder1(x)

        x = F.interpolate(
            x,
            size=original_size,
            mode="bilinear",
            align_corners=False,
        )

        return torch.sigmoid(self.output_layer(x))