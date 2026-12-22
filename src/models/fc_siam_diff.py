"""FC-Siam-Diff baseline (Daudt et al., IEEE ICIP 2018) implemented from scratch."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBlock(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_convs: int = 2,
        use_bn: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = in_ch
        for _ in range(num_convs):
            layers.append(nn.Conv2d(c_in, out_ch, kernel_size=3, padding=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0.0:
                layers.append(nn.Dropout2d(dropout))
            c_in = out_ch
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FCSiamDiff(nn.Module):
    """Fully Convolutional Siamese-Difference U-Net for binary change detection."""

    def __init__(
        self,
        in_channels: int = 3,
        base_channels: int = 16,
        use_bn: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        )

        self.enc1 = _ConvBlock(in_channels, c1, num_convs=2, use_bn=use_bn, dropout=dropout)
        self.enc2 = _ConvBlock(c1, c2, num_convs=2, use_bn=use_bn, dropout=dropout)
        self.enc3 = _ConvBlock(c2, c3, num_convs=3, use_bn=use_bn, dropout=dropout)
        self.enc4 = _ConvBlock(c3, c4, num_convs=3, use_bn=use_bn, dropout=dropout)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.up4 = nn.ConvTranspose2d(c4, c4, kernel_size=2, stride=2)
        self.dec4 = _ConvBlock(c4 * 2, c3, num_convs=3, use_bn=use_bn, dropout=dropout)

        self.up3 = nn.ConvTranspose2d(c3, c3, kernel_size=2, stride=2)
        self.dec3 = _ConvBlock(c3 * 2, c2, num_convs=3, use_bn=use_bn, dropout=dropout)

        self.up2 = nn.ConvTranspose2d(c2, c2, kernel_size=2, stride=2)
        self.dec2 = _ConvBlock(c2 * 2, c1, num_convs=2, use_bn=use_bn, dropout=dropout)

        self.up1 = nn.ConvTranspose2d(c1, c1, kernel_size=2, stride=2)
        self.dec1 = _ConvBlock(c1 * 2, c1, num_convs=1, use_bn=use_bn, dropout=0.0)
        self.head = nn.Conv2d(c1, 1, kernel_size=1)

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f1 = self.enc1(x)
        f2 = self.enc2(self.pool(f1))
        f3 = self.enc3(self.pool(f2))
        f4 = self.enc4(self.pool(f3))
        return f1, f2, f3, f4

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        f1_a, f2_a, f3_a, f4_a = self._encode(t1)
        f1_b, f2_b, f3_b, f4_b = self._encode(t2)

        d4 = torch.abs(f4_a - f4_b)
        x = self.up4(self.pool(f4_a) - self.pool(f4_b))
        if x.shape[-2:] != d4.shape[-2:]:
            x = F.interpolate(x, size=d4.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec4(torch.cat([x, d4], dim=1))

        d3 = torch.abs(f3_a - f3_b)
        x = self.up3(x)
        if x.shape[-2:] != d3.shape[-2:]:
            x = F.interpolate(x, size=d3.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec3(torch.cat([x, d3], dim=1))

        d2 = torch.abs(f2_a - f2_b)
        x = self.up2(x)
        if x.shape[-2:] != d2.shape[-2:]:
            x = F.interpolate(x, size=d2.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec2(torch.cat([x, d2], dim=1))

        d1 = torch.abs(f1_a - f1_b)
        x = self.up1(x)
        if x.shape[-2:] != d1.shape[-2:]:
            x = F.interpolate(x, size=d1.shape[-2:], mode="bilinear", align_corners=False)
        x = self.dec1(torch.cat([x, d1], dim=1))

        return self.head(x)
