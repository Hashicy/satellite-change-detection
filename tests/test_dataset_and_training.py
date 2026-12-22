"""Integration tests for leak-free patching, corruptions, and training loop."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from src.datasets import CORRUPTION_NAMES, ChangeDetectionDataset, prepare_levir_patches
from src.models import build_model
from src.training import ChangeDetectionTrainer
from src.utils.config import load_config


def _create_synthetic_levir_scene(split_dir: Path, name: str, size: int = 128) -> None:
    for sub in ("A", "B", "label"):
        (split_dir / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(abs(hash(name)) % (2**32))
    img_a = rng.integers(30, 200, size=(size, size, 3), dtype=np.uint8)
    img_b = img_a.copy()
    mask = np.zeros((size, size), dtype=np.uint8)
    # Add a synthetic building change block
    img_b[16:48, 16:48] = np.array([220, 80, 60], dtype=np.uint8)
    mask[16:48, 16:48] = 255

    Image.fromarray(img_a).save(split_dir / "A" / f"{name}.png")
    Image.fromarray(img_b).save(split_dir / "B" / f"{name}.png")
    Image.fromarray(mask).save(split_dir / "label" / f"{name}.png")


class TestDatasetAndTraining(unittest.TestCase):
    def test_patching_leak_guard_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            out_dir = tmp_path / "processed"
            _create_synthetic_levir_scene(raw_dir / "train", "scene_1", size=128)
            _create_synthetic_levir_scene(raw_dir / "val", "scene_2", size=128)
            _create_synthetic_levir_scene(raw_dir / "test", "scene_3", size=128)

            manifest = prepare_levir_patches(raw_dir, out_dir, patch_size=64, stride=64)
            self.assertEqual(manifest["splits"]["train"]["num_patches"], 4)
            self.assertEqual(manifest["splits"]["val"]["num_patches"], 4)
            self.assertEqual(manifest["splits"]["test"]["num_patches"], 4)
            self.assertTrue((out_dir / "manifest.json").exists())

            # Inject scene overlap and confirm leakage guard raises
            _create_synthetic_levir_scene(raw_dir / "test", "scene_1", size=128)
            with self.assertRaises(RuntimeError):
                prepare_levir_patches(raw_dir, out_dir, patch_size=64, stride=64)

    def test_corruptions_and_smoke_training_pctf_cd(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_dir = tmp_path / "raw"
            proc_dir = tmp_path / "processed"
            run_dir = tmp_path / "run"

            for i in range(2):
                _create_synthetic_levir_scene(raw_dir / "train", f"train_{i}", size=128)
            _create_synthetic_levir_scene(raw_dir / "val", "val_0", size=128)
            _create_synthetic_levir_scene(raw_dir / "test", "test_0", size=128)
            prepare_levir_patches(raw_dir, proc_dir, patch_size=64, stride=64)

            # Verify every controlled corruption runs cleanly
            for cname in CORRUPTION_NAMES:
                ds_c = ChangeDetectionDataset(
                    proc_dir / "test", is_train=False, corruption=cname, severity=3, seed=7
                )
                item = ds_c[0]
                self.assertEqual(item["t1"].shape, (3, 64, 64))
                self.assertEqual(item["t2"].shape, (3, 64, 64))
                self.assertEqual(item["mask"].shape, (1, 64, 64))

            cfg = load_config("configs/pctf_cd.yaml", base_path="configs/base.yaml")
            cfg["device"]["prefer"] = "cpu"
            cfg["device"]["num_workers"] = 0
            cfg["data"]["patch_size"] = 64
            cfg["model"]["pretrained"] = False
            cfg["model"]["embed_dim"] = 32
            cfg["training"]["epochs"] = 2
            cfg["training"]["batch_size"] = 2
            cfg["loss"]["consistency"]["warmup_epochs"] = 1

            train_ds = ChangeDetectionDataset(
                proc_dir / "train",
                is_train=True,
                dual_view=True,
                augment_cfg=cfg["data"]["augment"],
            )
            val_ds = ChangeDetectionDataset(proc_dir / "val", is_train=False, dual_view=False)
            train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
            val_loader = DataLoader(val_ds, batch_size=2, shuffle=False)

            model = build_model(cfg["model"])
            trainer = ChangeDetectionTrainer(model=model, cfg=cfg, run_dir=run_dir)
            history = trainer.fit(train_loader, val_loader, show_progress=False)

            self.assertEqual(len(history), 2)
            self.assertGreater(history[1]["train"]["cons_loss"], 0.0)
            self.assertTrue((run_dir / "checkpoints" / "best.pt").exists())
            self.assertTrue((run_dir / "checkpoints" / "last.pt").exists())
            self.assertTrue((run_dir / "model_profile.json").exists())
            history_lines = (run_dir / "history.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(history_lines), 2)
            parsed = json.loads(history_lines[-1])
            self.assertIn("val", parsed)
            self.assertIn("unchanged_fpr", parsed["val"])


if __name__ == "__main__":
    unittest.main()
