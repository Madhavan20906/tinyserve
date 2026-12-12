"""Attention over a paged KV cache.

Every forward pass works on a flat list of tokens from many sequences. The tokens of
each sequence are contiguous. Sequences with more than one new token (prefills and
prefill chunks) come first; sequences with exactly one new token (decodes) come last,
so the decode part can be batched into one kernel call.

KV cache layout per layer:  k_cache, v_cache  [num_blocks, block_size, num_kv_heads, head_dim]
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AttentionMetadata:
    # Per sequence (python lists, used for slicing on the host).
    query_lens: list[int]
    context_lens: list[int]  # tokens in cache after this step (= previous + query_len)
    query_start_loc: list[int]  # len = num_seqs + 1
    num_prefills: int  # first `num_prefills` sequences have query_len > 1
    # Device tensors.
    slot_mapping: torch.Tensor  # [num_tokens] int64, flat slot for each new token's K/V
    block_tables: torch.Tensor  # [num_seqs, max_blocks] int32
    context_lens_t: torch.Tensor  # [num_seqs] int32
    block_size: int

    @property
    def num_seqs(self) -> int:
        return len(self.query_lens)

    @property
    def num_decodes(self) -> int:
        return self.num_seqs - self.num_prefills

    @property
    def num_prefill_tokens(self) -> int:
        return self.query_start_loc[self.num_prefills]


def write_kv(k: torch.Tensor, v: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
             slot_mapping: torch.Tensor) -> None:
    nb, bs, h, d = k_cache.shape
    k_cache.view(nb * bs, h, d).index_copy_(0, slot_mapping, k)
    v_cache.view(nb * bs, h, d).index_copy_(0, slot_mapping, v)


def _gather_seq_kv(cache: torch.Tensor, block_table: torch.Tensor, ctx: int) -> torch.Tensor:
    bs = cache.shape[1]
    nblocks = (ctx + bs - 1) // bs
    if nblocks == 1:
        return cache[block_table[0], :ctx]
    return cache[block_table[:nblocks].long()].flatten(0, 1)[:ctx]


def prefill_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """Causal attention for one sequence whose query is the *last* q_len of ctx positions.

    q: [q_len, Hq, D], k/v: [ctx, Hkv, D] -> [q_len, Hq, D]
    """
    q_len, ctx = q.shape[0], k.shape[0]
    qh, kh, vh = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    gqa = qh.shape[0] != kh.shape[0]
    if q_len == ctx:
        out = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=scale, enable_gqa=gqa)
    else:
        # Query i sits at absolute position ctx - q_len + i and may see keys 0..that position.
        qpos = torch.arange(ctx - q_len, ctx, device=q.device)
        kpos = torch.arange(ctx, device=q.device)
        mask = kpos[None, :] <= qpos[:, None]
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask, scale=scale, enable_gqa=gqa)
    return out.transpose(0, 1)


def paged_decode_attention_ref(q: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor,
                               block_tables: torch.Tensor, context_lens: torch.Tensor,
                               scale: float, max_ctx: int | None = None) -> torch.Tensor:
    """PyTorch reference for single-token decode over a paged cache (gather + masked SDPA).

    q: [B, Hq, D] -> [B, Hq, D]
    """
    B = q.shape[0]
    bs = k_cache.shape[1]
    if max_ctx is None:
        max_ctx = int(context_lens.max().item())
    nblocks = (max_ctx + bs - 1) // bs
    if nblocks == 1:
        kk = k_cache[block_tables[:, 0].long(), :max_ctx]
        vv = v_cache[block_tables[:, 0].long(), :max_ctx]
    else:
        bt = block_tables[:, :nblocks].long()
        kk = k_cache[bt].flatten(1, 2)[:, :max_ctx]  # [B, L, Hkv, D]
        vv = v_cache[bt].flatten(1, 2)[:, :max_ctx]
    mask = torch.arange(max_ctx, device=q.device)[None, :] < context_lens[:, None].to(q.device)
    qh = q.unsqueeze(2)  # [B, Hq, 1, D]
    kh, vh = kk.transpose(1, 2), vv.transpose(1, 2)
    out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask[:, None, None, :], scale=scale,
                                         enable_gqa=qh.shape[1] != kh.shape[1])
    return out.squeeze(2)


def paged_decode_attention_eager(q, k_cache, v_cache, block_tables, context_lens, scale):
    """Plain matmul/softmax version (no SDPA), used as the 'eager' baseline in kernel benchmarks."""
    B, Hq, D = q.shape
    Hkv = k_cache.shape[2]
    bs = k_cache.shape[1]
    max_ctx = int(context_lens.max().item())
    nblocks = (max_ctx + bs - 1) // bs
    bt = block_tables[:, :nblocks].long()
    kk = k_cache[bt].flatten(1, 2)[:, :max_ctx].float()
    vv = v_cache[bt].flatten(1, 2)[:, :max_ctx].float()
    g = Hq // Hkv
    kk = kk.repeat_interleave(g, dim=2)
    vv = vv.repeat_interleave(g, dim=2)
    scores = torch.einsum("bhd,blhd->bhl", q.float(), kk) * scale
    mask = torch.arange(max_ctx, device=q.device)[None, :] < context_lens[:, None]
    scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
    p = scores.softmax(-1)
    return torch.einsum("bhl,blhd->bhd", p, vv).to(q.dtype)


def paged_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                    k_cache: torch.Tensor, v_cache: torch.Tensor,
                    meta: AttentionMetadata, scale: float, use_triton: bool = False) -> torch.Tensor:
    """q: [T, Hq, D], k/v: [T, Hkv, D] (already rotated). Returns [T, Hq, D]."""
    write_kv(k, v, k_cache, v_cache, meta.slot_mapping)
    out = torch.empty_like(q)
    qsl = meta.query_start_loc
    for i in range(meta.num_prefills):
        s, e = qsl[i], qsl[i + 1]
        ctx = meta.context_lens[i]
        if ctx == e - s:  # nothing cached before this chunk: use the fresh K/V directly
            kk, vv = k[s:e], v[s:e]
        else:
            kk = _gather_seq_kv(k_cache, meta.block_tables[i], ctx)
            vv = _gather_seq_kv(v_cache, meta.block_tables[i], ctx)
        out[s:e] = prefill_attention(q[s:e], kk, vv, scale)

    if meta.num_decodes:
        s = meta.num_prefill_tokens
        bt = meta.block_tables[meta.num_prefills:]
        cl = meta.context_lens_t[meta.num_prefills:]
        if use_triton:
            from tinyserve.kernels.paged_attention import paged_attention_decode
            out[s:] = paged_attention_decode(q[s:], k_cache, v_cache, bt, cl, scale)
        else:
            max_ctx = max(meta.context_lens[meta.num_prefills:])
            out[s:] = paged_decode_attention_ref(q[s:], k_cache, v_cache, bt, cl, scale, max_ctx)
    return out


def default_scale(head_dim: int) -> float:
    return 1.0 / math.sqrt(head_dim)
