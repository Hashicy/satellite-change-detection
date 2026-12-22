"""Weak-anchor perturbation consistency loss for appearance robustness."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def consistency_weight_schedule(
    epoch: int,
    target_weight: float,
    warmup_epochs: int = 5,
) -> float:
    """Smooth Gaussian/cosine ramp-up for consistency loss weight."""
    if target_weight <= 0.0:
        return 0.0
    if warmup_epochs <= 0 or epoch >= warmup_epochs:
        return float(target_weight)
    progress = max(0.0, min(1.0, (epoch + 1) / float(warmup_epochs)))
    ramp = 0.5 * (1.0 - math.cos(math.pi * progress))
    return float(target_weight * ramp)


class PerturbationConsistencyLoss(nn.Module):
    """Enforces prediction & temporal-difference invariance across appearance shifts.

    Gradients through the weakly augmented branch are explicitly stopped so the
    perturbed branch aligns to the cleaner anchor without trivial collapse.
    """

    def __init__(self, mode: str = "mse", eps: float = 1e-6) -> None:
        super().__init__()
        if mode not in {"mse", "kl"}:
            raise ValueError(f"Unsupported consistency mode: {mode!r}")
        self.mode = mode
        self.eps = eps

    def forward(
        self,
        logits_weak: torch.Tensor,
        logits_strong: torch.Tensor,
        diff_feats_weak: Sequence[torch.Tensor] | None = None,
        diff_feats_strong: Sequence[torch.Tensor] | None = None,
        feature_weight: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute total consistency loss and return (total, output_cons, feat_cons)."""
        with torch.no_grad():
            p_weak = torch.sigmoid(logits_weak.float()).detach()
        p_strong = torch.sigmoid(logits_strong.float())

        if self.mode == "mse":
            out_loss = F.mse_loss(p_strong, p_weak)
        else:
            p_w = p_weak.clamp(self.eps, 1.0 - self.eps)
            p_s = p_strong.clamp(self.eps, 1.0 - self.eps)
            kl = p_w * torch.log(p_w / p_s) + (1.0 - p_w) * torch.log(
                (1.0 - p_w) / (1.0 - p_s)
            )
            out_loss = kl.mean()

        feat_loss = logits_strong.new_zeros((), dtype=torch.float32)
        if (
            feature_weight > 0.0
            and diff_feats_weak is not None
            and diff_feats_strong is not None
        ):
            if len(diff_feats_weak) != len(diff_feats_strong):
                raise ValueError("Weak and strong difference feature lists must match in length.")
            losses = []
            for fw, fs in zip(diff_feats_weak, diff_feats_strong):
                # Cosine distance over channel dimension encourages direction-preserving
                # invariance while tolerating global feature-norm scaling.
                fw_det = fw.detach().float()
                fs_f = fs.float()
                cos_sim = F.cosine_similarity(fs_f, fw_det, dim=1, eps=self.eps)
                losses.append((1.0 - cos_sim).mean())
            if losses:
                feat_loss = torch.stack(losses).mean()

        total = out_loss + feature_weight * feat_loss
        return total, out_loss, feat_loss
