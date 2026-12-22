"""Unit tests for baseline and PCTF-CD architectures and profiler."""

from __future__ import annotations

import unittest

import torch

from src.evaluation.profiler import profile_model
from src.models import build_model


class TestModels(unittest.TestCase):
    def test_all_models_forward_and_backward(self) -> None:
        configs = [
            {"name": "fc_siam_diff", "in_channels": 3, "base_channels": 8},
            {"name": "resnet18_siam_unet", "in_channels": 3, "pretrained": False},
            {"name": "bit", "in_channels": 3, "pretrained": False, "token_dim": 16, "num_heads": 4},
            {
                "name": "pctf_cd",
                "in_channels": 3,
                "pretrained": False,
                "embed_dim": 32,
                "num_heads": 4,
                "attn_stages": [3, 4],
            },
        ]
        t1 = torch.randn(2, 3, 64, 64)
        t2 = torch.randn(2, 3, 64, 64)

        for cfg in configs:
            with self.subTest(model=cfg["name"]):
                model = build_model(cfg)
                out = model(t1, t2)
                self.assertEqual(out.shape, (2, 1, 64, 64))
                loss = out.mean()
                loss.backward()
                has_grad = any(p.grad is not None for p in model.parameters())
                self.assertTrue(has_grad)

    def test_pctf_cd_return_features_and_zero_change_identity(self) -> None:
        model = build_model(
            {
                "name": "pctf_cd",
                "pretrained": False,
                "embed_dim": 32,
                "num_heads": 4,
                "attn_stages": [3, 4],
            }
        )
        model.eval()
        t1 = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            out = model(t1, t1.clone(), return_features=True)
        self.assertIsInstance(out, dict)
        self.assertEqual(out["logits"].shape, (1, 1, 64, 64))
        self.assertEqual(len(out["diff_features"]), 4)
        for feat in out["diff_features"]:
            self.assertAlmostEqual(float(feat.abs().max().item()), 0.0, places=6)

    def test_profiler_reports_metrics(self) -> None:
        model = build_model({"name": "fc_siam_diff", "base_channels": 8})
        stats = profile_model(model, device=torch.device("cpu"), input_shape=(1, 3, 64, 64), warmup=1, runs=2)
        self.assertGreater(stats["total_params"], 0)
        self.assertGreater(stats["macs_g"], 0.0)
        self.assertGreater(stats["flops_g"], 0.0)
        self.assertGreater(stats["latency_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
