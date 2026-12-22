"""Segmentation losses tailored for imbalanced binary change detection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Per-batch soft Dice loss operating directly on raw logits."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        targets_f = targets.float()

        dims = tuple(range(1, probs.ndim))
        intersection = (probs * targets_f).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + targets_f.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        return 1.0 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Combined Binary Cross-Entropy (with logits) and Soft Dice loss."""

    def __init__(
        self,
        dice_weight: float = 1.0,
        pos_weight: float = 1.0,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.register_buffer(
            "pos_weight",
            torch.tensor([pos_weight], dtype=torch.float32),
            persistent=False,
        )
        self.dice = SoftDiceLoss(smooth=smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_f = targets.float()
        bce = F.binary_cross_entropy_with_logits(
            logits.float(),
            targets_f,
            pos_weight=self.pos_weight.to(device=logits.device, dtype=torch.float32),
        )
        if self.dice_weight <= 0.0:
            return bce
        return bce + self.dice_weight * self.dice(logits, targets_f)
