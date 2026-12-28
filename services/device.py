"""GPU handling, including sharing a small GPU between several models."""
import ctypes
import gc
import os
from contextlib import contextmanager

import torch


def pick_device(env_name: str) -> str:
    """Read a device from the environment; "auto" uses the GPU if there is one."""
    wanted = os.getenv(env_name, "auto").lower()
    if wanted == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if wanted.startswith("cuda") and not torch.cuda.is_available():
        print(f"[GPU] {env_name}={wanted}, but no GPU is available. Using the CPU.")
        return "cpu"
    return wanted


def low_vram() -> bool:
    """LOW_VRAM=auto turns itself on for GPUs under 10 GB."""
    wanted = os.getenv("LOW_VRAM", "auto").lower()
    if wanted != "auto":
        return wanted in ("1", "true", "yes")
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(0).total_memory < 10 * 1024**3


@contextmanager
def on_device(model, device: str):
    """Put a model on its device, and move it back to RAM afterwards if VRAM is low."""
    try:
        model.to(device)  # inside the try, so a full GPU is cleaned up too
        yield model
    finally:
        if device != "cpu" and low_vram():
            model.to("cpu")
            torch.cuda.empty_cache()
            release_ram()


def release_ram():
    """Return freed memory to Linux, which otherwise keeps gigabytes reserved."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):  # not glibc
        pass
