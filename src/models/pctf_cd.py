"""PCTF-CD: Lightweight Multi-Scale Siamese CNN-Transformer for Robust Change Detection."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.resnet_siam_unet import ResNet18FeatureExtractor


class TemporalDiffFusion(nn.Module):
    """Multi-scale temporal difference with bitemporal context gating.

    Preserves exact zero-difference identity: when f1 == f2, |f1 - f2| == 0 and
    all gated terms vanish identically.
    """

    def __init__(self, in_ch: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_ch, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
        )
        self.diff_refine = nn.Conv2d(
            embed_dim, embed_dim, kernel_size=3, padding=1, bias=False
        )
        self.gate = nn.Sequential(
            nn.Conv2d(embed_dim * 3, embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.GELU(),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        p1 = self.proj(f1)
        p2 = self.proj(f2)
        abs_diff = torch.abs(p1 - p2)
        gate_weights = self.gate(torch.cat([p1, p2, abs_diff], dim=1))
        return abs_diff * gate_weights + self.diff_refine(abs_diff)


class LightweightTemporalAttention(nn.Module):
    """Pre-norm Multi-Head Self-Attention + Depthwise-Conv FFN for difference maps."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        mlp_ratio: float = 2.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, bias=False)
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            bias=False,
            batch_first=True,
        )
        self.pos_conv = nn.Conv2d(
            dim, dim, kernel_size=3, padding=1, groups=dim, bias=False
        )
        self.norm2 = nn.LayerNorm(dim, bias=False)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim, bias=False),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        # Conditional positional encoding via depthwise conv
        x_pos = x + self.pos_conv(x)
        tokens = x_pos.flatten(2).transpose(1, 2)  # (B, HW, C)

        nt = self.norm1(tokens)
        attn_out, _ = self.attn(nt, nt, nt, need_weights=False)
        tokens = tokens + attn_out
        tokens = tokens + self.ffn(self.norm2(tokens))

        return tokens.transpose(1, 2).view(b, c, h, w)


class PCTFCD(nn.Module):
    """Perturbation-Consistent Temporal Feature Change Detection network."""

    def __init__(
        self,
        pretrained: bool = True,
        in_channels: int = 3,
        embed_dim: int = 128,
        num_heads: int = 4,
        attn_stages: Sequence[int] = (3, 4),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = ResNet18FeatureExtractor(
            pretrained=pretrained, in_channels=in_channels
        )
        self.attn_stages = set(attn_stages)

        self.diff_fusions = nn.ModuleList(
            [TemporalDiffFusion(c, embed_dim) for c in self.encoder.out_channels]
        )
        self.attn_blocks = nn.ModuleDict(
            {
                str(stage_idx): LightweightTemporalAttention(
                    dim=embed_dim, num_heads=num_heads, dropout=dropout
                )
                for stage_idx in sorted(self.attn_stages)
            }
        )

        # Top-down FPN-style multi-scale fusion
        self.fpn_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(embed_dim),
                    nn.GELU(),
                )
                for _ in range(3)
            ]
        )

        self.head = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(embed_dim // 2),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(embed_dim // 2, 1, kernel_size=1),
        )

    def forward(
        self,
        t1: torch.Tensor,
        t2: torch.Tensor,
        return_features: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor | list[torch.Tensor]]:
        feats_a = self.encoder(t1)
        feats_b = self.encoder(t2)

        diff_feats: list[torch.Tensor] = []
        for idx, (fa, fb, fusion) in enumerate(
            zip(feats_a, feats_b, self.diff_fusions), start=1
        ):
            d = fusion(fa, fb)
            if idx in self.attn_stages:
                d = self.attn_blocks[str(idx)](d)
            diff_feats.append(d)

        # Top-down multi-scale aggregation from 1/32 -> 1/4
        x = diff_feats[-1]
        for level_idx in range(2, -1, -1):
            target = diff_feats[level_idx]
            x = F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)
            x = self.fpn_convs[level_idx](x + target)

        x = F.interpolate(x, size=t1.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.head(x)

        if return_features:
            return {"logits": logits, "diff_features": diff_feats}
        return logits
