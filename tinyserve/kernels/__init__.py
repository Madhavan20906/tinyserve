"""Triton kernels. They run on CUDA, or on CPU through Triton's interpreter (TRITON_INTERPRET=1)."""

import os

try:
    import triton  # noqa: F401

    HAS_TRITON = True
except Exception:  # pragma: no cover
    HAS_TRITON = False


def triton_usable(device) -> bool:
    if not HAS_TRITON:
        return False
    dev = getattr(device, "type", str(device))
    return dev == "cuda" or os.environ.get("TRITON_INTERPRET") == "1"
