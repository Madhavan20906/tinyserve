"""Paged-attention decode kernel in Triton.

Grid: (num_seqs, num_kv_heads). Each program handles all query heads that share one KV
head (GQA group), so every K/V block is loaded from memory once per group instead of
once per query head. It walks the sequence's block table and keeps an online softmax
(running max m, running sum l, unnormalised accumulator acc) in fp32, the same
recurrence FlashAttention uses, so no [heads x context] score matrix is materialised.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _paged_decode_kernel(out_ptr, q_ptr, k_cache_ptr, v_cache_ptr, block_tables_ptr, context_lens_ptr,
                         scale,
                         stride_qb, stride_qh, stride_ob, stride_oh,
                         stride_cb, stride_cs, stride_ch, stride_bt,
                         GROUP: tl.constexpr, GROUP_P: tl.constexpr, BLOCK_SIZE: tl.constexpr,
                         HEAD_DIM: tl.constexpr):
    seq = tl.program_id(0)
    kv_head = tl.program_id(1)
    ctx = tl.load(context_lens_ptr + seq)

    g = tl.arange(0, GROUP_P)
    g_mask = g < GROUP
    heads = kv_head * GROUP + g
    d = tl.arange(0, HEAD_DIM)
    s = tl.arange(0, BLOCK_SIZE)

    q = tl.load(q_ptr + seq * stride_qb + heads[:, None] * stride_qh + d[None, :],
                mask=g_mask[:, None], other=0.0).to(tl.float32)
    q = q * scale

    m_i = tl.zeros([GROUP_P], dtype=tl.float32) - float("inf")
    l_i = tl.zeros([GROUP_P], dtype=tl.float32)
    acc = tl.zeros([GROUP_P, HEAD_DIM], dtype=tl.float32)

    num_blocks = tl.cdiv(ctx, BLOCK_SIZE)
    for b in range(0, num_blocks):
        block = tl.load(block_tables_ptr + seq * stride_bt + b).to(tl.int64)
        tok = b * BLOCK_SIZE + s
        t_mask = tok < ctx
        kv_off = block * stride_cb + s[:, None] * stride_cs + kv_head * stride_ch + d[None, :]
        k = tl.load(k_cache_ptr + kv_off, mask=t_mask[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_cache_ptr + kv_off, mask=t_mask[:, None], other=0.0).to(tl.float32)
        # scores [GROUP_P, BLOCK_SIZE]
        scores = tl.sum(q[:, None, :] * k[None, :, :], axis=2)
        scores = tl.where(t_mask[None, :], scores, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        p = tl.exp(scores - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.sum(p[:, :, None] * v[None, :, :], axis=1)
        m_i = m_new

    out = acc / l_i[:, None]
    tl.store(out_ptr + seq * stride_ob + heads[:, None] * stride_oh + d[None, :],
             out.to(out_ptr.dtype.element_ty), mask=g_mask[:, None])


def paged_attention_decode(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                           block_tables: torch.Tensor, context_lens: torch.Tensor,
                           scale: float) -> torch.Tensor:
    """q: [B, Hq, D]; caches: [num_blocks, block_size, Hkv, D]; block_tables: [B, max_blocks] int32;
    context_lens: [B] int32 (every entry >= 1). Returns [B, Hq, D]."""
    B, Hq, D = q.shape
    _, bs, Hkv, _ = k_cache.shape
    assert Hq % Hkv == 0
    assert D == triton.next_power_of_2(D) and bs == triton.next_power_of_2(bs)
    assert k_cache.is_contiguous() and v_cache.is_contiguous() and q.stride(-1) == 1
    group = Hq // Hkv
    out = torch.empty_like(q)
    if B == 0:
        return out
    block_tables = block_tables.contiguous()
    _paged_decode_kernel[(B, Hkv)](
        out, q, k_cache, v_cache, block_tables, context_lens, scale,
        q.stride(0), q.stride(1), out.stride(0), out.stride(1),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2), block_tables.stride(0),
        GROUP=group, GROUP_P=max(triton.next_power_of_2(group), 1), BLOCK_SIZE=bs, HEAD_DIM=D,
        num_warps=8 if D >= 128 else 4,
    )
    return out
