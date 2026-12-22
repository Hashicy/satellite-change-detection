"""CLI entrypoint for clean, corrupted, and cross-domain evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from src.datasets import CORRUPTION_NAMES, ChangeDetectionDataset
from src.evaluation import BinaryChangeMeter, profile_model
from src.models import build_model
from src.utils.config import load_config
from src.utils.device import resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a change detection checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to saved .pt checkpoint.")
    parser.add_argument("--config", type=str, default=None, help="Optional YAML config override.")
    parser.add_argument("--base-config", type=str, default="configs/base.yaml")
    parser.add_argument("--split-dir", type=str, default=None, help="Dataset split directory (defaults to test/).")
    parser.add_argument("--severities", type=int, nargs="+", default=[3], help="Corruption severities (1..5).")
    parser.add_argument("--skip-corruptions", action="store_true", help="Evaluate clean split only.")
    parser.add_argument("--output", type=str, default=None, help="Output JSON report path.")
    return parser.parse_args()


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    boundary_tolerance: int,
) -> dict[str, float]:
    model.eval()
    meter = BinaryChangeMeter(
        threshold=threshold,
        boundary_tolerance=boundary_tolerance,
    )
    for batch in loader:
        t1 = batch["t1"].to(device, non_blocking=True)
        t2 = batch["t2"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        out = model(t1, t2)
        logits = out["logits"] if isinstance(out, dict) else out
        meter.update(logits, mask)
    return meter.compute()


def main() -> None:
    args = parse_args()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or load_config(args.config, base_path=args.base_config)
    if args.config is not None:
        cfg = load_config(args.config, base_path=args.base_config)

    device = resolve_device(str(cfg.get("device", {}).get("prefer", "auto")))
    model = build_model(cfg["model"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    data_cfg = cfg["data"]
    split_dir = Path(args.split_dir) if args.split_dir else (Path(data_cfg["root_dir"]) / "test")
    mean = tuple(data_cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(data_cfg.get("std", (0.229, 0.224, 0.225)))
    batch_size = int(cfg.get("training", {}).get("batch_size", 4))
    num_workers = int(cfg.get("device", {}).get("num_workers", 4))
    threshold = float(cfg.get("evaluation", {}).get("threshold", 0.5))
    tol = int(cfg.get("evaluation", {}).get("boundary_tolerance", 2))
    seed = int(cfg.get("experiment", {}).get("seed", 42))

    clean_ds = ChangeDetectionDataset(split_dir=split_dir, mean=mean, std=std, is_train=False, seed=seed)
    clean_loader = DataLoader(clean_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    clean_metrics = evaluate_loader(model, clean_loader, device, threshold, tol)

    patch_size = int(data_cfg.get("patch_size", 256))
    in_ch = int(cfg["model"].get("in_channels", 3))
    efficiency = profile_model(model, device=device, input_shape=(1, in_ch, patch_size, patch_size))

    report: dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "split_dir": str(split_dir),
        "efficiency": efficiency,
        "clean": clean_metrics,
        "corruptions": {},
    }

    if not args.skip_corruptions:
        all_f1: list[float] = []
        all_fpr: list[float] = []
        for sev in args.severities:
            sev_results: dict[str, dict[str, float]] = {}
            for cname in CORRUPTION_NAMES:
                ds = ChangeDetectionDataset(
                    split_dir=split_dir,
                    mean=mean,
                    std=std,
                    is_train=False,
                    corruption=cname,
                    severity=sev,
                    seed=seed,
                )
                loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
                metrics = evaluate_loader(model, loader, device, threshold, tol)
                sev_results[cname] = metrics
                all_f1.append(metrics["f1"])
                all_fpr.append(metrics["unchanged_fpr"])
            report["corruptions"][f"severity_{sev}"] = sev_results

        report["mean_corruption_f1"] = sum(all_f1) / max(1, len(all_f1))
        report["mean_corruption_fpr"] = sum(all_fpr) / max(1, len(all_fpr))

    out_path = (
        Path(args.output)
        if args.output
        else Path(args.checkpoint).resolve().parent.parent / "eval_report.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
