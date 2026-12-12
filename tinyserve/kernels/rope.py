"""Fused rotary embedding for q and k in Triton, applied in place.

One program handles one token: it loads cos/sin for that token's position once and
rotates every query head and every key head (neox layout: halves of the head dim).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(ptr, stride_t, stride_h, t, cos, sin, NH: tl.constexpr, NH_P: tl.constexpr,
            HALF: tl.constexpr):
    h = tl.arange(0, NH_P)
    d = tl.arange(0, HALF)
    mask = (h < NH)[:, None]
    base = ptr + t * stride_t + h[:, None] * stride_h + d[None, :]
    x1 = tl.load(base, mask=mask, other=0.0)
    x2 = tl.load(base + HALF, mask=mask, other=0.0)
    x1f = x1.to(tl.float32)
    x2f = x2.to(tl.float32)
    o1 = x1f * cos[None, :] - x2f * sin[None, :]
    o2 = x2f * cos[None, :] + x1f * sin[None, :]
    tl.store(base, o1.to(x1.dtype), mask=mask)
    tl.store(base + HALF, o2.to(x1.dtype), mask=mask)


@triton.jit
def _rope_kernel(q_ptr, k_ptr, pos_ptr, cos_ptr, sin_ptr,
                 stride_qt, stride_qh, stride_kt, stride_kh, stride_c,
                 NQ: tl.constexpr, NQ_P: tl.constexpr, NK: tl.constexpr, NK_P: tl.constexpr,
                 HALF: tl.constexpr):
    t = tl.program_id(0)
    pos = tl.load(pos_ptr + t)
    d = tl.arange(0, HALF)
    cos = tl.load(cos_ptr + pos * stride_c + d)  # the cache stores cat(f, f); first half suffices
    sin = tl.load(sin_ptr + pos * stride_c + d)
    _rotate(q_ptr, stride_qt, stride_qh, t, cos, sin, NQ, NQ_P, HALF)
    _rotate(k_ptr, stride_kt, stride_kh, t, cos, sin, NK, NK_P, HALF)


def rope_inplace(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor,
                 cos: torch.Tensor, sin: torch.Tensor) -> None:
    """q: [T, Hq, D], k: [T, Hkv, D] (last dim contiguous), cos/sin: [max_pos, D] fp32."""
    T, NQ, D = q.shape
    NK = k.shape[1]
    half = D // 2
    assert half == triton.next_power_of_2(half), "head_dim/2 must be a power of two"
    assert q.stride(-1) == 1 and k.stride(-1) == 1 and cos.is_contiguous() and sin.is_contiguous()
    if T == 0:
        return
    _rope_kernel[(T,)](
        q, k, positions, cos, sin,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), cos.stride(0),
        NQ=NQ, NQ_P=triton.next_power_of_2(NQ), NK=NK, NK_P=triton.next_power_of_2(NK), HALF=half,
    )
