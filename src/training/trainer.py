"""Device-agnostic training and validation engine for change detection."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.evaluation.metrics import BinaryChangeMeter
from src.evaluation.profiler import profile_model
from src.losses import BCEDiceLoss, PerturbationConsistencyLoss, consistency_weight_schedule
from src.utils.device import resolve_device


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 5,
    min_lr_ratio: float = 0.01,
) -> LambdaLR:
    """Linear warmup followed by cosine decay down to ``min_lr_ratio * base_lr``."""

    def lr_lambda(epoch: int) -> float:
        if warmup_epochs > 0 and epoch < warmup_epochs:
            return float(epoch + 1) / float(warmup_epochs)
        denom = max(1, total_epochs - warmup_epochs)
        progress = min(1.0, max(0.0, (epoch - warmup_epochs) / float(denom)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _unpack_model_output(
    output: torch.Tensor | dict[str, Any],
) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
    if isinstance(output, dict):
        return output["logits"], output.get("diff_features")
    return output, None


class ChangeDetectionTrainer:
    """Handles supervised and perturbation-consistent training, validation, and checkpointing."""

    def __init__(
        self,
        model: nn.Module,
        cfg: dict[str, Any],
        run_dir: str | Path | None = None,
    ) -> None:
        self.cfg = cfg
        device_cfg = cfg.get("device", {})
        self.device = resolve_device(str(device_cfg.get("prefer", "auto")))
        self.use_amp = bool(device_cfg.get("amp", True)) and self.device.type == "cuda"

        self.model = model.to(self.device)
        train_cfg = cfg.get("training", {})
        loss_cfg = cfg.get("loss", {})
        eval_cfg = cfg.get("evaluation", {})

        self.epochs = int(train_cfg.get("epochs", 80))
        self.grad_accum_steps = max(1, int(train_cfg.get("grad_accum_steps", 1)))
        self.grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))
        self.val_every = max(1, int(train_cfg.get("val_every", 1)))

        self.seg_criterion = BCEDiceLoss(
            dice_weight=float(loss_cfg.get("dice_weight", 1.0)),
            pos_weight=float(loss_cfg.get("pos_weight", 1.0)),
        ).to(self.device)

        cons_cfg = loss_cfg.get("consistency", {})
        self.cons_enabled = bool(cons_cfg.get("enabled", False))
        self.cons_target_weight = float(cons_cfg.get("weight", 0.0))
        self.cons_feature_weight = float(cons_cfg.get("feature_weight", 0.0))
        self.cons_warmup_epochs = int(cons_cfg.get("warmup_epochs", 5))
        self.cons_criterion = PerturbationConsistencyLoss(
            mode=str(cons_cfg.get("mode", "mse"))
        ).to(self.device)

        lr = float(train_cfg.get("lr", 1e-4))
        min_lr = float(train_cfg.get("min_lr", 1e-6))
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
        )
        self.scheduler = build_warmup_cosine_scheduler(
            self.optimizer,
            total_epochs=self.epochs,
            warmup_epochs=int(train_cfg.get("warmup_epochs", 5)),
            min_lr_ratio=min_lr / max(lr, 1e-12),
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.threshold = float(eval_cfg.get("threshold", 0.5))
        self.boundary_tolerance = int(eval_cfg.get("boundary_tolerance", 2))

        exp_name = str(cfg.get("experiment", {}).get("name", "run"))
        base_out = Path(cfg.get("experiment", {}).get("output_dir", "experiments"))
        self.run_dir = Path(run_dir) if run_dir is not None else (base_out / exp_name)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_f1 = -1.0

    def _forward_model(
        self,
        t1: torch.Tensor,
        t2: torch.Tensor,
        return_features: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        if return_features and hasattr(self.model, "forward"):
            try:
                out = self.model(t1, t2, return_features=True)
                return _unpack_model_output(out)
            except TypeError:
                pass
        return _unpack_model_output(self.model(t1, t2))

    def train_one_epoch(
        self,
        loader: DataLoader,
        epoch: int,
        show_progress: bool = True,
    ) -> dict[str, float]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        cons_weight = (
            consistency_weight_schedule(
                epoch,
                target_weight=self.cons_target_weight,
                warmup_epochs=self.cons_warmup_epochs,
            )
            if self.cons_enabled
            else 0.0
        )

        meter = BinaryChangeMeter(
            threshold=self.threshold,
            boundary_tolerance=self.boundary_tolerance,
        )
        total_loss_sum = 0.0
        seg_loss_sum = 0.0
        cons_loss_sum = 0.0
        steps = 0

        iterator = tqdm(loader, desc=f"Epoch {epoch + 1}/{self.epochs}", leave=False) if show_progress else loader
        for step, batch in enumerate(iterator):
            t1 = batch["t1"].to(self.device, non_blocking=True)
            t2 = batch["t2"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)
            has_strong = self.cons_enabled and cons_weight > 0.0 and "t1_strong" in batch

            need_feats = has_strong and self.cons_feature_weight > 0.0
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits_w, feats_w = self._forward_model(t1, t2, return_features=need_feats)
                seg_loss = self.seg_criterion(logits_w, mask)
                loss = seg_loss
                cons_val = logits_w.new_zeros(())

                if has_strong:
                    t1_s = batch["t1_strong"].to(self.device, non_blocking=True)
                    t2_s = batch["t2_strong"].to(self.device, non_blocking=True)
                    logits_s, feats_s = self._forward_model(t1_s, t2_s, return_features=need_feats)
                    cons_total, _, _ = self.cons_criterion(
                        logits_w,
                        logits_s,
                        diff_feats_weak=feats_w,
                        diff_feats_strong=feats_s,
                        feature_weight=self.cons_feature_weight,
                    )
                    loss = seg_loss + cons_weight * cons_total
                    cons_val = cons_total.detach()

                scaled_loss = loss / float(self.grad_accum_steps)

            self.scaler.scale(scaled_loss).backward()

            if (step + 1) % self.grad_accum_steps == 0 or (step + 1) == len(loader):
                if self.grad_clip_norm > 0.0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            meter.update(logits_w.detach(), mask)
            total_loss_sum += float(loss.detach().item())
            seg_loss_sum += float(seg_loss.detach().item())
            cons_loss_sum += float(cons_val.item())
            steps += 1

        metrics = meter.compute()
        metrics["loss"] = total_loss_sum / max(1, steps)
        metrics["seg_loss"] = seg_loss_sum / max(1, steps)
        metrics["cons_loss"] = cons_loss_sum / max(1, steps)
        metrics["cons_weight"] = cons_weight
        metrics["lr"] = float(self.optimizer.param_groups[0]["lr"])
        return metrics

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        self.model.eval()
        meter = BinaryChangeMeter(
            threshold=self.threshold,
            boundary_tolerance=self.boundary_tolerance,
        )
        loss_sum = 0.0
        steps = 0

        for batch in loader:
            t1 = batch["t1"].to(self.device, non_blocking=True)
            t2 = batch["t2"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.use_amp):
                logits, _ = self._forward_model(t1, t2, return_features=False)
                loss = self.seg_criterion(logits, mask)

            meter.update(logits, mask)
            loss_sum += float(loss.item())
            steps += 1

        metrics = meter.compute()
        metrics["loss"] = loss_sum / max(1, steps)
        return metrics

    def save_checkpoint(self, filename: str, epoch: int, val_metrics: dict[str, float] | None = None) -> Path:
        path = self.ckpt_dir / filename
        torch.save(
            {
                "epoch": epoch,
                "best_val_f1": self.best_val_f1,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict(),
                "val_metrics": val_metrics or {},
                "config": self.cfg,
            },
            path,
        )
        return path

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        show_progress: bool = True,
    ) -> list[dict[str, Any]]:
        history_path = self.run_dir / "history.jsonl"
        profile_path = self.run_dir / "model_profile.json"
        if not profile_path.exists():
            patch_size = int(self.cfg.get("data", {}).get("patch_size", 256))
            in_ch = int(self.cfg.get("model", {}).get("in_channels", 3))
            profile = profile_model(
                self.model,
                device=self.device,
                input_shape=(1, in_ch, patch_size, patch_size),
                warmup=2,
                runs=5,
            )
            with profile_path.open("w", encoding="utf-8") as handle:
                json.dump(profile, handle, indent=2)

        history: list[dict[str, Any]] = []
        for epoch in range(self.epochs):
            train_metrics = self.train_one_epoch(
                train_loader, epoch=epoch, show_progress=show_progress
            )
            self.scheduler.step()

            record: dict[str, Any] = {"epoch": epoch + 1, "train": train_metrics}
            if (epoch + 1) % self.val_every == 0 or (epoch + 1) == self.epochs:
                val_metrics = self.evaluate(val_loader)
                record["val"] = val_metrics
                if val_metrics["f1"] > self.best_val_f1:
                    self.best_val_f1 = val_metrics["f1"]
                    self.save_checkpoint("best.pt", epoch=epoch + 1, val_metrics=val_metrics)
                self.save_checkpoint("last.pt", epoch=epoch + 1, val_metrics=val_metrics)

            history.append(record)
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

        return history
