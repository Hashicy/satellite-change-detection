"""Model registry and factory for baseline and proposed architectures."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from src.models.bit import BIT
from src.models.fc_siam_diff import FCSiamDiff
from src.models.pctf_cd import PCTFCD
from src.models.resnet_siam_unet import ResNet18SiamUNet

__all__ = ["BIT", "FCSiamDiff", "PCTFCD", "ResNet18SiamUNet", "build_model"]


def build_model(model_cfg: dict[str, Any]) -> nn.Module:
    """Construct a change detection model from YAML model configuration."""
    name = str(model_cfg.get("name", "pctf_cd")).lower()
    in_channels = int(model_cfg.get("in_channels", 3))

    if name == "fc_siam_diff":
        return FCSiamDiff(
            in_channels=in_channels,
            base_channels=int(model_cfg.get("base_channels", 16)),
            use_bn=bool(model_cfg.get("use_bn", True)),
            dropout=float(model_cfg.get("dropout", 0.0)),
        )
    if name == "resnet18_siam_unet":
        return ResNet18SiamUNet(
            pretrained=bool(model_cfg.get("pretrained", True)),
            in_channels=in_channels,
        )
    if name == "bit":
        return BIT(
            pretrained=bool(model_cfg.get("pretrained", True)),
            in_channels=in_channels,
            token_dim=int(model_cfg.get("token_dim", 32)),
            num_tokens=int(model_cfg.get("num_tokens", 4)),
            num_heads=int(model_cfg.get("num_heads", 8)),
            enc_depth=int(model_cfg.get("enc_depth", 1)),
            dec_depth=int(model_cfg.get("dec_depth", 4)),
            dropout=float(model_cfg.get("dropout", 0.0)),
        )
    if name == "pctf_cd":
        return PCTFCD(
            pretrained=bool(model_cfg.get("pretrained", True)),
            in_channels=in_channels,
            embed_dim=int(model_cfg.get("embed_dim", 128)),
            num_heads=int(model_cfg.get("num_heads", 4)),
            attn_stages=tuple(model_cfg.get("attn_stages", (3, 4))),
            dropout=float(model_cfg.get("dropout", 0.1)),
        )
    raise ValueError(f"Unknown model name: {name!r}")
