"""Streaming evaluation metrics for imbalanced binary change detection."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def extract_binary_boundary(mask: torch.Tensor) -> torch.Tensor:
    """Extract 1-pixel inner boundary of binary foreground masks of shape (B, 1, H, W)."""
    m = (mask > 0.5).float()
    eroded = 1.0 - F.max_pool2d(1.0 - m, kernel_size=3, stride=1, padding=1)
    return (m - eroded).clamp(0.0, 1.0)


class BinaryChangeMeter:
    """Memory-bounded streaming meter for pixel-level change detection metrics.

    Computes Change F1, IoU, Precision, Recall, Overall Accuracy (OA), Unchanged-pixel
    False Positive Rate (FPR), Boundary F1, quantized PR-AUC, and Expected Calibration
    Error (ECE) without storing full-dataset prediction tensors in memory.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        boundary_tolerance: int = 2,
        pr_bins: int = 1024,
        ece_bins: int = 15,
    ) -> None:
        self.threshold = threshold
        self.boundary_tolerance = boundary_tolerance
        self.pr_bins = pr_bins
        self.ece_bins = ece_bins
        self.reset()

    def reset(self) -> None:
        self.tp = 0
        self.fp = 0
        self.tn = 0
        self.fn = 0

        self.boundary_pred_hits = 0
        self.boundary_pred_total = 0
        self.boundary_gt_hits = 0
        self.boundary_gt_total = 0

        self.pos_hist = torch.zeros(self.pr_bins, dtype=torch.int64)
        self.neg_hist = torch.zeros(self.pr_bins, dtype=torch.int64)

        self.ece_bin_total = torch.zeros(self.ece_bins, dtype=torch.int64)
        self.ece_bin_correct = torch.zeros(self.ece_bins, dtype=torch.float64)
        self.ece_bin_conf = torch.zeros(self.ece_bins, dtype=torch.float64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """Accumulate batch predictions (raw logits) and binary targets."""
        probs = torch.sigmoid(logits.detach().float()).clamp(0.0, 1.0)
        gt = targets.detach() > 0.5
        pred = probs >= self.threshold

        self.tp += int((pred & gt).sum().item())
        self.fp += int((pred & ~gt).sum().item())
        self.tn += int((~pred & ~gt).sum().item())
        self.fn += int((~pred & gt).sum().item())

        # Dataset-level Boundary F1 via morphological boundary extraction
        pred_b = extract_binary_boundary(pred.float())
        gt_b = extract_binary_boundary(gt.float())
        k = 2 * self.boundary_tolerance + 1
        dil_gt = F.max_pool2d(gt_b, kernel_size=k, stride=1, padding=self.boundary_tolerance)
        dil_pred = F.max_pool2d(pred_b, kernel_size=k, stride=1, padding=self.boundary_tolerance)

        self.boundary_pred_hits += int(((pred_b > 0.5) & (dil_gt > 0.5)).sum().item())
        self.boundary_pred_total += int((pred_b > 0.5).sum().item())
        self.boundary_gt_hits += int(((gt_b > 0.5) & (dil_pred > 0.5)).sum().item())
        self.boundary_gt_total += int((gt_b > 0.5).sum().item())

        # Streaming quantized histogram for PR-AUC
        flat_probs = probs.reshape(-1).cpu()
        flat_gt = gt.reshape(-1).cpu()
        pr_idx = (flat_probs * (self.pr_bins - 1)).round().to(torch.int64).clamp(0, self.pr_bins - 1)
        if flat_gt.any():
            self.pos_hist += torch.bincount(pr_idx[flat_gt], minlength=self.pr_bins)
        if (~flat_gt).any():
            self.neg_hist += torch.bincount(pr_idx[~flat_gt], minlength=self.pr_bins)

        # Streaming ECE over foreground probability confidence (or predicted class confidence)
        conf = torch.where(pred.reshape(-1).cpu(), flat_probs, 1.0 - flat_probs)
        correct = (pred.reshape(-1).cpu() == flat_gt).to(torch.float64)
        ece_idx = (conf * self.ece_bins).floor().to(torch.int64).clamp(0, self.ece_bins - 1)
        self.ece_bin_total += torch.bincount(ece_idx, minlength=self.ece_bins)
        self.ece_bin_correct += torch.bincount(
            ece_idx, weights=correct, minlength=self.ece_bins
        )
        self.ece_bin_conf += torch.bincount(
            ece_idx, weights=conf.to(torch.float64), minlength=self.ece_bins
        )

    def _compute_pr_auc(self) -> float:
        total_pos = int(self.pos_hist.sum().item())
        if total_pos == 0:
            return 0.0
        # Sweep thresholds from highest probability bin down to 0
        cum_tp = torch.cumsum(self.pos_hist.flip(0), dim=0).to(torch.float64)
        cum_fp = torch.cumsum(self.neg_hist.flip(0), dim=0).to(torch.float64)
        denom = cum_tp + cum_fp
        precision = torch.where(denom > 0, cum_tp / denom.clamp(min=1.0), torch.ones_like(cum_tp))
        recall = cum_tp / float(total_pos)

        # Anchor at (recall=0, precision=1)
        r_prev = torch.cat([torch.zeros(1, dtype=torch.float64), recall[:-1]])
        delta_r = recall - r_prev
        return float((precision * delta_r).sum().item())

    def _compute_ece(self) -> float:
        total = int(self.ece_bin_total.sum().item())
        if total == 0:
            return 0.0
        non_empty = self.ece_bin_total > 0
        counts = self.ece_bin_total[non_empty].to(torch.float64)
        acc = self.ece_bin_correct[non_empty] / counts
        conf = self.ece_bin_conf[non_empty] / counts
        return float(((counts / float(total)) * (acc - conf).abs()).sum().item())

    def compute(self) -> dict[str, float]:
        """Return dictionary of all accumulated evaluation metrics."""
        eps = 1e-8
        tp, fp, tn, fn = float(self.tp), float(self.fp), float(self.tn), float(self.fn)
        total = tp + fp + tn + fn

        precision = tp / (tp + fp + eps)
        recall = tp / (tp + fn + eps)
        f1 = (2.0 * precision * recall) / (precision + recall + eps)
        iou = tp / (tp + fp + fn + eps)
        oa = (tp + tn) / (total + eps)
        unchanged_fpr = fp / (fp + tn + eps)

        b_prec = self.boundary_pred_hits / (self.boundary_pred_total + eps)
        b_rec = self.boundary_gt_hits / (self.boundary_gt_total + eps)
        boundary_f1 = (2.0 * b_prec * b_rec) / (b_prec + b_rec + eps)

        return {
            "f1": f1,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "oa": oa,
            "unchanged_fpr": unchanged_fpr,
            "boundary_f1": boundary_f1,
            "pr_auc": self._compute_pr_auc(),
            "ece": self._compute_ece(),
        }
