"""Unit tests for losses, stop-gradient behavior, and streaming evaluation metrics."""

from __future__ import annotations

import unittest

import torch

from src.evaluation.metrics import BinaryChangeMeter
from src.losses import BCEDiceLoss, PerturbationConsistencyLoss, consistency_weight_schedule


class TestLossesAndMetrics(unittest.TestCase):
    def test_bce_dice_loss_and_pos_weight(self) -> None:
        loss_fn = BCEDiceLoss(dice_weight=1.0, pos_weight=2.0)
        logits = torch.randn(2, 1, 16, 16, requires_grad=True)
        targets = (torch.rand(2, 1, 16, 16) > 0.8).float()
        loss = loss_fn(logits, targets)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_consistency_stops_gradient_on_weak_branch(self) -> None:
        for mode in ("mse", "kl"):
            with self.subTest(mode=mode):
                cons = PerturbationConsistencyLoss(mode=mode)
                logits_w = torch.randn(2, 1, 16, 16, requires_grad=True)
                logits_s = torch.randn(2, 1, 16, 16, requires_grad=True)
                feat_w = [torch.randn(2, 8, 8, 8, requires_grad=True)]
                feat_s = [torch.randn(2, 8, 8, 8, requires_grad=True)]

                total, _, _ = cons(
                    logits_w,
                    logits_s,
                    diff_feats_weak=feat_w,
                    diff_feats_strong=feat_s,
                    feature_weight=0.5,
                )
                total.backward()

                self.assertIsNone(logits_w.grad)
                self.assertIsNone(feat_w[0].grad)
                self.assertIsNotNone(logits_s.grad)
                self.assertIsNotNone(feat_s[0].grad)
                self.assertGreater(float(logits_s.grad.abs().sum().item()), 0.0)
                self.assertGreater(float(feat_s[0].grad.abs().sum().item()), 0.0)

    def test_consistency_warmup_schedule(self) -> None:
        w0 = consistency_weight_schedule(epoch=0, target_weight=0.5, warmup_epochs=5)
        w4 = consistency_weight_schedule(epoch=4, target_weight=0.5, warmup_epochs=5)
        self.assertGreater(w0, 0.0)
        self.assertLess(w0, 0.5)
        self.assertAlmostEqual(w4, 0.5, places=6)

    def test_binary_change_meter_exact_and_boundary_f1(self) -> None:
        meter = BinaryChangeMeter(threshold=0.5, boundary_tolerance=1)
        gt = torch.zeros(1, 1, 32, 32)
        gt[:, :, 8:20, 8:20] = 1.0

        # Perfect prediction logits
        logits = torch.where(gt > 0.5, torch.full_like(gt, 6.0), torch.full_like(gt, -6.0))
        meter.update(logits, gt)
        metrics = meter.compute()

        self.assertAlmostEqual(metrics["f1"], 1.0, places=5)
        self.assertAlmostEqual(metrics["iou"], 1.0, places=5)
        self.assertAlmostEqual(metrics["unchanged_fpr"], 0.0, places=6)
        self.assertAlmostEqual(metrics["boundary_f1"], 1.0, places=5)
        self.assertGreater(metrics["pr_auc"], 0.99)
        self.assertLess(metrics["ece"], 0.01)


if __name__ == "__main__":
    unittest.main()
