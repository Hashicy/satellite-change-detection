"""Model parameter, MAC/FLOP, latency, and peak-memory profiler."""

from __future__ import annotations

import time
from typing import Any

import torch
import torch.nn as nn

from src.utils.device import synchronize_device


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": int(total), "trainable_params": int(trainable)}


@torch.no_grad()
def estimate_macs(
    model: nn.Module,
    input_shape: tuple[int, int, int, int] = (1, 3, 256, 256),
) -> int:
    """Estimate Conv2d + Linear MACs for a single bitemporal forward pass on CPU."""
    was_training = model.training
    model_cpu = model.eval()
    device = next(model_cpu.parameters()).device
    macs = 0
    handles = []

    def conv_hook(module: nn.Conv2d, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal macs
        out_c, out_h, out_w = output.shape[1], output.shape[2], output.shape[3]
        kernel_ops = (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        macs += int(output.shape[0]) * out_c * out_h * out_w * kernel_ops

    def linear_hook(module: nn.Linear, inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        nonlocal macs
        batch_elems = output.numel() // module.out_features
        macs += int(batch_elems * module.in_features * module.out_features)

    for m in model_cpu.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(linear_hook))

    try:
        x1 = torch.zeros(input_shape, device=device)
        x2 = torch.zeros(input_shape, device=device)
        model_cpu(x1, x2)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return int(macs)


@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    input_shape: tuple[int, int, int, int] = (1, 3, 256, 256),
    warmup: int = 5,
    runs: int = 20,
) -> dict[str, Any]:
    """Measure synchronized inference latency, FPS, and CUDA peak memory."""
    was_training = model.training
    model.eval()
    model.to(device)
    x1 = torch.randn(input_shape, device=device)
    x2 = torch.randn(input_shape, device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup):
        _ = model(x1, x2)
    synchronize_device(device)

    start = time.perf_counter()
    for _ in range(runs):
        _ = model(x1, x2)
    synchronize_device(device)
    elapsed = time.perf_counter() - start

    latency_ms = (elapsed / max(runs, 1)) * 1000.0
    fps = (input_shape[0] * runs) / max(elapsed, 1e-9)
    peak_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)
        if device.type == "cuda"
        else None
    )

    model.train(was_training)
    return {
        "device": str(device),
        "input_shape": list(input_shape),
        "latency_ms": float(latency_ms),
        "fps": float(fps),
        "peak_vram_mb": float(peak_vram_mb) if peak_vram_mb is not None else None,
    }


def profile_model(
    model: nn.Module,
    device: torch.device,
    input_shape: tuple[int, int, int, int] = (1, 3, 256, 256),
    warmup: int = 5,
    runs: int = 20,
) -> dict[str, Any]:
    """Collect parameter count, estimated MACs/FLOPs, and runtime benchmark."""
    model.to(device)
    params = count_parameters(model)
    macs = estimate_macs(model, input_shape=input_shape)
    bench = benchmark_inference(
        model,
        device=device,
        input_shape=input_shape,
        warmup=warmup,
        runs=runs,
    )
    return {
        **params,
        "params_m": params["total_params"] / 1e6,
        "macs_g": macs / 1e9,
        "flops_g": (2 * macs) / 1e9,
        **bench,
    }
