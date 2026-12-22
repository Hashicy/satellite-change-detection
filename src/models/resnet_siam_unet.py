"""Shared ResNet-18 backbone and bridge Siamese U-Net baseline."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18FeatureExtractor(nn.Module):
    """Extracts 4 multi-scale feature maps (1/4, 1/8, 1/16, 1/32) from ResNet-18."""

    out_channels = (64, 128, 256, 512)

    def __init__(self, pretrained: bool = True, in_channels: int = 3) -> None:
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        if in_channels != 3:
            old_conv = backbone.conv1
            backbone.conv1 = nn.Conv2d(
                in_channels,
                old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False,
            )

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return f1, f2, f3, f4


class _DecoderStage(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


class ResNet18SiamUNet(nn.Module):
    """Bridge baseline: shared ResNet-18 encoder + multi-scale abs-diff U-Net decoder."""

    def __init__(self, pretrained: bool = True, in_channels: int = 3) -> None:
        super().__init__()
        self.encoder = ResNet18FeatureExtractor(
            pretrained=pretrained, in_channels=in_channels
        )
        c1, c2, c3, c4 = self.encoder.out_channels

        self.dec3 = _DecoderStage(c4, c3, 256)
        self.dec2 = _DecoderStage(256, c2, 128)
        self.dec1 = _DecoderStage(128, c1, 64)
        self.head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        f1_a, f2_a, f3_a, f4_a = self.encoder(t1)
        f1_b, f2_b, f3_b, f4_b = self.encoder(t2)

        d4 = torch.abs(f4_a - f4_b)
        d3 = torch.abs(f3_a - f3_b)
        d2 = torch.abs(f2_a - f2_b)
        d1 = torch.abs(f1_a - f1_b)

        x = self.dec3(d4, d3)
        x = self.dec2(x, d2)
        x = self.dec1(x, d1)
        x = F.interpolate(x, size=t1.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(x)
