"""CLI entrypoint for training baseline and PCTF-CD models."""

from __future__ import annotations

import argparse
from pathlib import Path

from torch.utils.data import DataLoader

from src.datasets import ChangeDetectionDataset
from src.models import build_model
from src.training import ChangeDetectionTrainer
from src.utils.config import load_config
from src.utils.device import resolve_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a satellite change detection model.")
    parser.add_argument("--config", type=str, required=True, help="Experiment YAML config path.")
    parser.add_argument("--base-config", type=str, default="configs/base.yaml", help="Base YAML config path.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Optional override for batch size.")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional explicit run output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, base_path=args.base_config)
    if args.epochs is not None:
        cfg.setdefault("training", {})["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg.setdefault("training", {})["batch_size"] = args.batch_size

    seed = int(cfg.get("experiment", {}).get("seed", 42))
    set_seed(seed)

    data_cfg = cfg["data"]
    root_dir = Path(data_cfg["root_dir"])
    mean = tuple(data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(data_cfg.get("std", (0.229, 0.224, 0.225)))

    train_ds = ChangeDetectionDataset(
        split_dir=root_dir / "train",
        mean=mean,
        std=std,
        is_train=True,
        dual_view=bool(data_cfg.get("dual_view", False)),
        strong_aug_prob=float(data_cfg.get("strong_aug_prob", 0.0)),
        augment_cfg=data_cfg.get("augment", {}),
        seed=seed,
    )
    val_ds = ChangeDetectionDataset(
        split_dir=root_dir / "val",
        mean=mean,
        std=std,
        is_train=False,
        dual_view=False,
        seed=seed,
    )

    device = resolve_device(str(cfg.get("device", {}).get("prefer", "auto")))
    pin_memory = device.type == "cuda"
    num_workers = int(cfg.get("device", {}).get("num_workers", 4))
    batch_size = int(cfg.get("training", {}).get("batch_size", 4))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = build_model(cfg["model"])
    trainer = ChangeDetectionTrainer(model=model, cfg=cfg, run_dir=args.run_dir)
    history = trainer.fit(train_loader, val_loader)
    print(f"Training complete. Best validation F1: {trainer.best_val_f1:.4f} (epochs={len(history)})")


if __name__ == "__main__":
    main()
