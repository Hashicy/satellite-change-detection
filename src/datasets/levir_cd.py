"""LEVIR-CD offline patching (leak-free splits) and PyTorch Dataset."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.datasets.corruptions import (
    AsymmetricPhotometricAug,
    apply_controlled_corruption,
)


def _find_image_pairs(split_dir: Path) -> list[tuple[Path, Path, Path]]:
    dir_a = split_dir / "A"
    dir_b = split_dir / "B"
    dir_l = split_dir / "label"
    if not (dir_a.is_dir() and dir_b.is_dir() and dir_l.is_dir()):
        raise FileNotFoundError(
            f"Expected A/, B/, and label/ directories inside {split_dir}"
        )

    files_a = sorted(p for p in dir_a.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})
    pairs: list[tuple[Path, Path, Path]] = []
    for path_a in files_a:
        path_b = dir_b / path_a.name
        path_l = dir_l / path_a.name
        if not path_b.exists() or not path_l.exists():
            raise FileNotFoundError(f"Missing matching B or label file for {path_a.name}")
        pairs.append((path_a, path_b, path_l))
    return pairs


def prepare_levir_patches(
    raw_root: str | Path,
    out_root: str | Path,
    patch_size: int = 256,
    stride: int = 256,
) -> dict[str, Any]:
    """Slice LEVIR-CD scenes into non-overlapping patches while strictly preserving splits.

    Verifies that scene filenames across train/val/test are disjoint before cropping.
    """
    raw_dir = Path(raw_root)
    out_dir = Path(out_root)
    splits = ("train", "val", "test")

    split_scenes: dict[str, set[str]] = {}
    split_pairs: dict[str, list[tuple[Path, Path, Path]]] = {}
    for split in splits:
        pairs = _find_image_pairs(raw_dir / split)
        split_pairs[split] = pairs
        split_scenes[split] = {p[0].stem for p in pairs}

    # Verify zero scene-level leakage across splits
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            overlap = split_scenes[s1] & split_scenes[s2]
            if overlap:
                raise RuntimeError(
                    f"Scene overlap detected between {s1} and {s2}: {sorted(overlap)[:5]}"
                )

    manifest: dict[str, Any] = {
        "patch_size": patch_size,
        "stride": stride,
        "splits": {},
    }

    for split in splits:
        for sub in ("A", "B", "label"):
            (out_dir / split / sub).mkdir(parents=True, exist_ok=True)

        records = []
        for path_a, path_b, path_l in split_pairs[split]:
            img_a = np.asarray(Image.open(path_a).convert("RGB"))
            img_b = np.asarray(Image.open(path_b).convert("RGB"))
            mask = np.asarray(Image.open(path_l).convert("L"))

            h, w = mask.shape[:2]
            if img_a.shape[:2] != (h, w) or img_b.shape[:2] != (h, w):
                raise ValueError(f"Shape mismatch in scene {path_a.name}")

            for y in range(0, h - patch_size + 1, stride):
                for x in range(0, w - patch_size + 1, stride):
                    patch_name = f"{path_a.stem}_y{y}_x{x}.png"
                    pa = img_a[y : y + patch_size, x : x + patch_size]
                    pb = img_b[y : y + patch_size, x : x + patch_size]
                    pm = (mask[y : y + patch_size, x : x + patch_size] > 127).astype(np.uint8) * 255

                    Image.fromarray(pa).save(out_dir / split / "A" / patch_name)
                    Image.fromarray(pb).save(out_dir / split / "B" / patch_name)
                    Image.fromarray(pm).save(out_dir / split / "label" / patch_name)

                    records.append(
                        {
                            "patch": patch_name,
                            "scene": path_a.stem,
                            "y": y,
                            "x": x,
                            "change_ratio": float((pm > 0).mean()),
                        }
                    )

        manifest["splits"][split] = {
            "num_scenes": len(split_pairs[split]),
            "num_patches": len(records),
            "patches": records,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    return manifest


class ChangeDetectionDataset(Dataset):
    """PyTorch Dataset for bitemporal change detection patches.

    Supports single-view mode (for supervised baselines) and dual-view mode
    (emitting geometrically aligned weak and strongly perturbed views for PCTF-CD).
    """

    def __init__(
        self,
        split_dir: str | Path,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        is_train: bool = False,
        dual_view: bool = False,
        strong_aug_prob: float = 0.0,
        augment_cfg: dict[str, Any] | None = None,
        corruption: str | None = None,
        severity: int = 3,
        seed: int = 42,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.pairs = _find_image_pairs(self.split_dir)
        self.mean = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
        self.is_train = is_train
        self.dual_view = dual_view and is_train
        self.strong_aug_prob = float(strong_aug_prob) if is_train else 0.0
        self.augment_cfg = augment_cfg or {}
        self.corruption = corruption
        self.severity = severity
        self.seed = seed

        self.hflip_prob = float(self.augment_cfg.get("hflip_prob", 0.5))
        self.vflip_prob = float(self.augment_cfg.get("vflip_prob", 0.5))
        self.rot90_prob = float(self.augment_cfg.get("rot90_prob", 0.5))
        self.strong_aug = AsymmetricPhotometricAug(
            self.augment_cfg.get("strong_photometric", {})
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def _apply_geometric(
        self,
        t1: np.ndarray,
        t2: np.ndarray,
        mask: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if rng.random() < self.hflip_prob:
            t1 = np.ascontiguousarray(t1[:, ::-1])
            t2 = np.ascontiguousarray(t2[:, ::-1])
            mask = np.ascontiguousarray(mask[:, ::-1])
        if rng.random() < self.vflip_prob:
            t1 = np.ascontiguousarray(t1[::-1, :])
            t2 = np.ascontiguousarray(t2[::-1, :])
            mask = np.ascontiguousarray(mask[::-1, :])
        if rng.random() < self.rot90_prob:
            k = int(rng.integers(1, 4))
            t1 = np.ascontiguousarray(np.rot90(t1, k=k))
            t2 = np.ascontiguousarray(np.rot90(t2, k=k))
            mask = np.ascontiguousarray(np.rot90(mask, k=k))
        return t1, t2, mask

    def _to_tensor(self, img: np.ndarray) -> torch.Tensor:
        normed = (img - self.mean) / self.std
        return torch.from_numpy(normed.transpose(2, 0, 1).copy()).float()

    def __getitem__(self, idx: int) -> dict[str, Any]:
        path_a, path_b, path_l = self.pairs[idx]
        t1 = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float32) / 255.0
        t2 = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float32) / 255.0
        mask = (np.asarray(Image.open(path_l).convert("L"), dtype=np.float32) > 127.0).astype(
            np.float32
        )

        if self.corruption is not None:
            t1, t2 = apply_controlled_corruption(
                t1,
                t2,
                corruption=self.corruption,
                severity=self.severity,
                seed=self.seed + idx,
            )

        rng = np.random.default_rng()
        if self.is_train:
            t1, t2, mask = self._apply_geometric(t1, t2, mask, rng)
            if not self.dual_view and self.strong_aug_prob > 0.0 and rng.random() < self.strong_aug_prob:
                t1, t2 = self.strong_aug(t1, t2, rng=rng)

        mask_tensor = torch.from_numpy(mask[None, ...].copy()).float()
        sample: dict[str, Any] = {
            "t1": self._to_tensor(t1),
            "t2": self._to_tensor(t2),
            "mask": mask_tensor,
            "name": path_a.name,
        }

        if self.dual_view:
            t1_s, t2_s = self.strong_aug(t1, t2, rng=rng)
            sample["t1_strong"] = self._to_tensor(t1_s)
            sample["t2_strong"] = self._to_tensor(t2_s)

        return sample
