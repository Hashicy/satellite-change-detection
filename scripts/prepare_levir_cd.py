"""Prepare leak-free 256x256 LEVIR-CD patches from raw train/val/test folders."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.datasets import prepare_levir_patches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Slice LEVIR-CD scenes into leak-free patches.")
    parser.add_argument("--raw-dir", type=str, default="data/raw/levir_cd")
    parser.add_argument("--out-dir", type=str, default="data/processed/levir_cd_256")
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = prepare_levir_patches(
        raw_root=args.raw_dir,
        out_root=args.out_dir,
        patch_size=args.patch_size,
        stride=args.stride,
    )
    for split, info in manifest["splits"].items():
        print(f"{split}: {info['num_scenes']} scenes -> {info['num_patches']} patches")


if __name__ == "__main__":
    main()
