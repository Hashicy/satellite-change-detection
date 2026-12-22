"""Controlled photometric, seasonal, shadow, and misalignment perturbations."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


CORRUPTION_NAMES = (
    "illumination_brightness",
    "illumination_contrast_gamma",
    "seasonal_color",
    "synthetic_shadow",
    "sensor_noise",
    "misregistration",
)


def _to_float_rgb(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint8:
        return img.astype(np.float32) / 255.0
    return np.clip(img.astype(np.float32), 0.0, 1.0)


def _adjust_hsv(
    img: np.ndarray,
    hue_delta: float,
    sat_scale: float,
    val_scale: float = 1.0,
) -> np.ndarray:
    uint8_img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(uint8_img, cv2.COLOR_RGB2HSV).astype(np.float32)
    # OpenCV H channel is in [0, 179]
    hsv[..., 0] = (hsv[..., 0] + hue_delta * 180.0) % 180.0
    hsv[..., 1] = np.clip(hsv[..., 1] * sat_scale, 0.0, 255.0)
    hsv[..., 2] = np.clip(hsv[..., 2] * val_scale, 0.0, 255.0)
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    return rgb.astype(np.float32) / 255.0


def _apply_synthetic_shadow(
    img: np.ndarray,
    rng: np.random.Generator,
    strength: float,
    num_shadows: int = 2,
) -> np.ndarray:
    h, w, _ = img.shape
    mask = np.ones((h, w), dtype=np.float32)
    for _ in range(num_shadows):
        n_verts = int(rng.integers(3, 6))
        pts = np.stack(
            [rng.integers(0, w, size=n_verts), rng.integers(0, h, size=n_verts)],
            axis=1,
        ).astype(np.int32)
        poly = np.zeros((h, w), dtype=np.float32)
        cv2.fillPoly(poly, [pts], 1.0)
        ksize = int(rng.choice([15, 25, 35]))
        poly = cv2.GaussianBlur(poly, (ksize, ksize), sigmaX=0)
        mask = np.minimum(mask, 1.0 - strength * poly)
    return np.clip(img * mask[..., None], 0.0, 1.0)


class AsymmetricPhotometricAug:
    """Applies independent realistic appearance shifts to T1 and T2 images."""

    def __init__(self, cfg: dict[str, Any] | None = None) -> None:
        cfg = cfg or {}
        self.brightness = float(cfg.get("brightness", 0.3))
        self.contrast = float(cfg.get("contrast", 0.3))
        self.gamma_range = tuple(cfg.get("gamma_range", (0.75, 1.35)))
        self.hue_shift = float(cfg.get("hue_shift", 0.06))
        self.saturation_scale = tuple(cfg.get("saturation_scale", (0.7, 1.4)))
        self.shadow_prob = float(cfg.get("shadow_prob", 0.35))
        self.noise_std = float(cfg.get("noise_std", 0.025))

    def _perturb_single(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = _to_float_rgb(img)

        # Brightness & contrast
        alpha = float(rng.uniform(1.0 - self.contrast, 1.0 + self.contrast))
        beta = float(rng.uniform(-self.brightness, self.brightness))
        mean = out.mean(axis=(0, 1), keepdims=True)
        out = np.clip((out - mean) * alpha + mean + beta, 0.0, 1.0)

        # Gamma
        gamma = float(rng.uniform(self.gamma_range[0], self.gamma_range[1]))
        out = np.clip(np.power(np.clip(out, 1e-6, 1.0), gamma), 0.0, 1.0)

        # Seasonal/color-temperature shift
        hue_d = float(rng.uniform(-self.hue_shift, self.hue_shift))
        sat_s = float(rng.uniform(self.saturation_scale[0], self.saturation_scale[1]))
        out = _adjust_hsv(out, hue_delta=hue_d, sat_scale=sat_s)

        # Optional synthetic cloud/building shadow
        if rng.random() < self.shadow_prob:
            out = _apply_synthetic_shadow(
                out,
                rng=rng,
                strength=float(rng.uniform(0.25, 0.55)),
                num_shadows=int(rng.integers(1, 3)),
            )

        # Mild sensor noise
        if self.noise_std > 0:
            std = float(rng.uniform(0.0, self.noise_std))
            noise = rng.normal(0.0, std, size=out.shape).astype(np.float32)
            out = np.clip(out + noise, 0.0, 1.0)

        return out

    def __call__(
        self,
        t1: np.ndarray,
        t2: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = rng or np.random.default_rng()
        return self._perturb_single(t1, rng), self._perturb_single(t2, rng)


def apply_controlled_corruption(
    t1: np.ndarray,
    t2: np.ndarray,
    corruption: str,
    severity: int = 3,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply a deterministic controlled corruption of severity 1..5 to a pair.

    Perturbs T2 relative to T1 (except noise which can affect T2 sensor capture)
    so evaluation isolates false alarms induced by cross-date appearance shift.
    """
    if corruption not in CORRUPTION_NAMES:
        raise ValueError(f"Unknown corruption {corruption!r}; expected one of {CORRUPTION_NAMES}")
    if not 1 <= severity <= 5:
        raise ValueError(f"Severity must be in 1..5, got {severity}")

    rng = np.random.default_rng(seed)
    out1 = _to_float_rgb(t1)
    out2 = _to_float_rgb(t2)
    level = severity / 5.0

    if corruption == "illumination_brightness":
        sign = 1.0 if rng.random() >= 0.5 else -1.0
        delta = sign * (0.08 + 0.27 * level)
        out2 = np.clip(out2 + delta, 0.0, 1.0)
    elif corruption == "illumination_contrast_gamma":
        alpha = 1.0 - 0.45 * level if rng.random() < 0.5 else 1.0 + 0.55 * level
        gamma = 1.0 + (0.65 * level if rng.random() >= 0.5 else -0.35 * level)
        mean = out2.mean(axis=(0, 1), keepdims=True)
        out2 = np.clip((out2 - mean) * alpha + mean, 0.0, 1.0)
        out2 = np.clip(np.power(np.clip(out2, 1e-6, 1.0), gamma), 0.0, 1.0)
    elif corruption == "seasonal_color":
        hue_delta = (0.03 + 0.09 * level) * (1.0 if rng.random() >= 0.5 else -1.0)
        sat_scale = 1.0 + (0.55 * level if rng.random() >= 0.5 else -0.45 * level)
        out2 = _adjust_hsv(out2, hue_delta=hue_delta, sat_scale=sat_scale)
    elif corruption == "synthetic_shadow":
        out2 = _apply_synthetic_shadow(
            out2,
            rng=rng,
            strength=0.25 + 0.45 * level,
            num_shadows=1 + severity // 2,
        )
    elif corruption == "sensor_noise":
        std = 0.015 + 0.065 * level
        noise = rng.normal(0.0, std, size=out2.shape).astype(np.float32)
        out2 = np.clip(out2 + noise, 0.0, 1.0)
    elif corruption == "misregistration":
        max_shift = 1.0 + 3.0 * level  # up to 4 pixels at severity 5
        dx = float(rng.uniform(-max_shift, max_shift))
        dy = float(rng.uniform(-max_shift, max_shift))
        angle = float(rng.uniform(-1.5 * level, 1.5 * level))
        h, w, _ = out2.shape
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        mat[0, 2] += dx
        mat[1, 2] += dy
        out2 = cv2.warpAffine(
            out2,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    return out1, out2
