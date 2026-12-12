"""Fused (residual add +) RMSNorm in Triton. One program normalises one row."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(x_ptr, res_ptr, w_ptr, out_ptr, stride_x, stride_r, stride_o, N, eps,
                    HAS_RESIDUAL: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(x_ptr + row * stride_x + cols, mask=mask, other=0.0)
    if HAS_RESIDUAL:
        r = tl.load(res_ptr + row * stride_r + cols, mask=mask, other=0.0)
        x = x + r  # in the activation dtype, like the unfused model
        tl.store(res_ptr + row * stride_r + cols, x, mask=mask)  # updated residual, in place
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) / N
    y = (xf * (1.0 / tl.sqrt(var + eps))).to(x.dtype)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    tl.store(out_ptr + row * stride_o + cols, y * w, mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, residual: torch.Tensor | None = None):
    """x: [T, N]. Without residual returns norm(x). With residual returns
    (norm(x + residual), x + residual); the residual buffer is updated in place."""
    assert x.dim() == 2 and x.stride(-1) == 1
    T, N = x.shape
    out = torch.empty_like(x)
    BLOCK = triton.next_power_of_2(N)
    if residual is not None:
        assert residual.shape == x.shape and residual.stride(-1) == 1
        residual = residual if residual.is_contiguous() else residual.contiguous()
    num_warps = 4 if BLOCK <= 1024 else 8
    _rmsnorm_kernel[(T,)](
        x, residual if residual is not None else x, weight, out,
        x.stride(0), residual.stride(0) if residual is not None else 0, out.stride(0), N, eps,
        HAS_RESIDUAL=residual is not None, BLOCK=BLOCK, num_warps=num_warps,
    )
    if residual is None:
        return out
    return out, residual
