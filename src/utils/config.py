"""YAML configuration loader with deep-merge inheritance."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = deepcopy(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(
    config_path: str | Path,
    base_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load a YAML config, optionally merging on top of a base YAML config."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}

    if base_path is not None:
        base_file = Path(base_path)
        with base_file.open("r", encoding="utf-8") as handle:
            base_cfg = yaml.safe_load(handle) or {}
        cfg = deep_merge(base_cfg, cfg)

    return cfg
