"""Shared helpers for the benchmark scripts."""

from __future__ import annotations

import json
import os
import platform
import time

import torch

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def env_info() -> dict:
    info = {"torch": torch.__version__, "python": platform.python_version(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["cuda"] = torch.version.cuda
    else:
        info["gpu"] = None
    try:
        import triton

        info["triton"] = triton.__version__
    except Exception:
        pass
    return info


def save_result(name: str, payload: dict) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    payload = {"env": env_info(), **payload}
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"wrote {path}")
    return path


def synthetic_prompts(n: int, input_len: int, vocab_size: int, seed: int = 0) -> list[list[int]]:
    """Random token prompts of a fixed length (avoid special ids at the top of the vocab)."""
    g = torch.Generator().manual_seed(seed)
    hi = min(vocab_size, 150000)
    return torch.randint(100, hi, (n, input_len), generator=g).tolist()


def percentile(xs: list[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
