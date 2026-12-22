"""Bitemporal Image Transformer (BIT; Chen et al., IEEE TGRS 2021) from scratch."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.resnet_siam_unet import ResNet18FeatureExtractor


class _TransformerEncoderLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nx = self.norm1(x)
        attn_out, _ = self.attn(nx, nx, nx, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class _TransformerDecoderLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, query: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(query)
        kv = self.norm_kv(memory)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        x = query + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class BIT(nn.Module):
    """Lightweight Bitemporal Image Transformer with ResNet-18 backbone."""

    def __init__(
        self,
        pretrained: bool = True,
        in_channels: int = 3,
        token_dim: int = 32,
        num_tokens: int = 4,
        num_heads: int = 8,
        enc_depth: int = 1,
        dec_depth: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.encoder = ResNet18FeatureExtractor(
            pretrained=pretrained, in_channels=in_channels
        )
        # Use 1/4-scale high-res semantic map fused from deeper stage as in BIT
        self.proj = nn.Conv2d(256, token_dim, kernel_size=1, bias=False)
        self.tokenizer = nn.Conv2d(token_dim, num_tokens, kernel_size=1, bias=False)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens * 2, token_dim))

        self.transformer_enc = nn.ModuleList(
            [_TransformerEncoderLayer(token_dim, num_heads, dropout=dropout) for _ in range(enc_depth)]
        )
        self.transformer_dec = nn.ModuleList(
            [_TransformerDecoderLayer(token_dim, num_heads, dropout=dropout) for _ in range(dec_depth)]
        )

        self.head = nn.Sequential(
            nn.Conv2d(token_dim, token_dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(token_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(token_dim, 1, kernel_size=1),
        )

    def _encode_map(self, x: torch.Tensor) -> torch.Tensor:
        _, _, f3, _ = self.encoder(x)
        # Upsample 1/16 stage to 1/4 resolution for fine spatial tokenization
        h, w = f3.shape[-2] * 4, f3.shape[-1] * 4
        feat = F.interpolate(f3, size=(h, w), mode="bilinear", align_corners=False)
        return self.proj(feat)

    def _tokenize(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        attn = self.tokenizer(feat).view(b, -1, h * w)
        attn = torch.softmax(attn, dim=-1)
        flat = feat.view(b, c, h * w).transpose(1, 2)  # (B, HW, C)
        return torch.bmm(attn, flat)  # (B, L, C)

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        f1 = self._encode_map(t1)
        f2 = self._encode_map(t2)
        b, c, h, w = f1.shape

        tok1 = self._tokenize(f1)
        tok2 = self._tokenize(f2)
        tokens = torch.cat([tok1, tok2], dim=1) + self.pos_embed

        for layer in self.transformer_enc:
            tokens = layer(tokens)

        t1_ctx, t2_ctx = tokens.chunk(2, dim=1)
        q1 = f1.view(b, c, h * w).transpose(1, 2)
        q2 = f2.view(b, c, h * w).transpose(1, 2)

        for layer in self.transformer_dec:
            q1 = layer(q1, t1_ctx)
            q2 = layer(q2, t2_ctx)

        x1 = q1.transpose(1, 2).view(b, c, h, w)
        x2 = q2.transpose(1, 2).view(b, c, h, w)
        diff = torch.abs(x1 - x2)
        diff = F.interpolate(diff, size=t1.shape[-2:], mode="bilinear", align_corners=False)
        return self.head(diff)
