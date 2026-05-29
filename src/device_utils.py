"""Cross-platform GPU device detection for VisionGuard."""

import torch


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_label(device: str) -> str:
    return {
        "cuda": "NVIDIA CUDA GPU",
        "mps": "Apple Silicon MPS",
        "cpu": "CPU (no GPU)",
    }.get(device, device)
