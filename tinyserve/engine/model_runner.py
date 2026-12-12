"""Turns a list of per-sequence work items into one model forward pass.

The runner owns the KV cache tensors (and CPU swap space). It knows nothing about
scheduling policy, so the main engine and the speculative decoder share it.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tinyserve.attention import AttentionMetadata
from tinyserve.config import EngineConfig, ModelConfig
from tinyserve.model.model import TransformerLM


@dataclass
class SeqInput:
    token_ids: list[int]  # the new tokens to run
    start_pos: int  # absolute position of token_ids[0] (= tokens already cached)
    block_table: list[int]
    num_logits: int = 1  # logits for the last `num_logits` new tokens (0 = none)


def kv_block_bytes(cfg: ModelConfig, block_size: int, dtype: torch.dtype) -> int:
    return cfg.kv_bytes_per_token(torch.tensor([], dtype=dtype).element_size()) * block_size


def profile_num_blocks(model: TransformerLM, cfg: ModelConfig, ecfg: EngineConfig,
                       device: torch.device, dtype: torch.dtype) -> int:
    """Size the KV cache from free memory after a worst-case forward pass (CUDA only)."""
    if ecfg.num_gpu_blocks is not None:
        return ecfg.num_gpu_blocks
    if device.type != "cuda":
        return 1024
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    n = min(ecfg.max_num_batched_tokens, ecfg.max_model_len)
    dummy_blocks = (n + ecfg.block_size - 1) // ecfg.block_size
    shape = (dummy_blocks, ecfg.block_size, cfg.num_kv_heads, cfg.head_dim)
    caches = [(torch.empty(shape, device=device, dtype=dtype), torch.empty(shape, device=device, dtype=dtype))
              for _ in range(cfg.num_layers)]
    runner_inputs = [SeqInput(token_ids=[0] * n, start_pos=0, block_table=list(range(dummy_blocks)))]
    meta, ids, pos, lidx, _ = build_inputs(runner_inputs, ecfg.block_size, device)
    with torch.inference_mode():
        model(ids, pos, caches, meta, lidx)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device)
    del caches
    torch.cuda.empty_cache()
    total = torch.cuda.get_device_properties(device).total_memory
    free_for_kv = total * ecfg.gpu_memory_utilization - peak
    blocks = int(free_for_kv // kv_block_bytes(cfg, ecfg.block_size, dtype))
    if blocks <= 0:
        raise RuntimeError("not enough GPU memory for the KV cache; lower max_num_batched_tokens")
    return blocks


def build_inputs(inputs: list[SeqInput], block_size: int, device: torch.device):
    """Order sequences (multi-token first, single-token decodes last) and build tensors.

    Returns (meta, input_ids, positions, logits_indices, order) where order[i] is the
    index in `inputs` of the i-th sequence in batch order.
    """
    order = sorted(range(len(inputs)), key=lambda i: len(inputs[i].token_ids) == 1)
    num_prefills = sum(1 for i in order if len(inputs[i].token_ids) > 1)
    ids, pos, slots, qlens, ctxs, qsl, lidx = [], [], [], [], [], [0], []
    max_blocks = max(1, max(len(inputs[i].block_table) for i in order))
    bt = torch.zeros((len(order), max_blocks), dtype=torch.int32)
    t = 0
    for row, i in enumerate(order):
        inp = inputs[i]
        n = len(inp.token_ids)
        ids.extend(inp.token_ids)
        for p in range(inp.start_pos, inp.start_pos + n):
            pos.append(p)
            slots.append(inp.block_table[p // block_size] * block_size + p % block_size)
        qlens.append(n)
        ctxs.append(inp.start_pos + n)
        qsl.append(qsl[-1] + n)
        bt[row, :len(inp.block_table)] = torch.tensor(inp.block_table, dtype=torch.int32)
        lidx.extend(range(t + n - inp.num_logits, t + n))
        t += n
    meta = AttentionMetadata(
        query_lens=qlens,
        context_lens=ctxs,
        query_start_loc=qsl,
        num_prefills=num_prefills,
        slot_mapping=torch.tensor(slots, dtype=torch.int64, device=device),
        block_tables=bt.to(device),
        context_lens_t=torch.tensor(ctxs, dtype=torch.int32, device=device),
        block_size=block_size,
    )
    return (meta, torch.tensor(ids, dtype=torch.int64, device=device),
            torch.tensor(pos, dtype=torch.int64, device=device),
            torch.tensor(lidx, dtype=torch.int64, device=device), order)


class ModelRunner:
    def __init__(self, model: TransformerLM, cfg: ModelConfig, ecfg: EngineConfig,
                 device: torch.device, dtype: torch.dtype, num_gpu_blocks: int) -> None:
        self.model = model
        self.cfg = cfg
        self.ecfg = ecfg
        self.device = device
        self.dtype = dtype
        self.block_size = ecfg.block_size
        self.num_gpu_blocks = num_gpu_blocks
        shape = (num_gpu_blocks, ecfg.block_size, cfg.num_kv_heads, cfg.head_dim)
        self.kv_caches = [(torch.zeros(shape, device=device, dtype=dtype),
                           torch.zeros(shape, device=device, dtype=dtype)) for _ in range(cfg.num_layers)]
        self.cpu_caches = []
        if ecfg.num_cpu_blocks > 0:
            cshape = (ecfg.num_cpu_blocks,) + shape[1:]
            pin = device.type == "cuda"
            self.cpu_caches = [(torch.zeros(cshape, dtype=dtype, pin_memory=pin),
                                torch.zeros(cshape, dtype=dtype, pin_memory=pin)) for _ in range(cfg.num_layers)]
        if ecfg.use_triton:
            from tinyserve.kernels import triton_usable

            if not triton_usable(device):
                raise ValueError("use_triton needs a CUDA device (or TRITON_INTERPRET=1 for CPU testing)")
        model.set_use_triton(ecfg.use_triton)

    def kv_cache_bytes(self) -> int:
        return sum(k.numel() * k.element_size() * 2 for k, _ in self.kv_caches)

    # ---- cache maintenance --------------------------------------------------------------
    def swap_out(self, mapping: list[tuple[int, int]]) -> None:
        if not mapping:
            return
        g = torch.tensor([m[0] for m in mapping], device=self.device)
        c = torch.tensor([m[1] for m in mapping])
        for (gk, gv), (ck, cv) in zip(self.kv_caches, self.cpu_caches):
            ck[c] = gk[g].cpu()
            cv[c] = gv[g].cpu()

    def swap_in(self, mapping: list[tuple[int, int]]) -> None:
        if not mapping:
            return
        c = torch.tensor([m[0] for m in mapping])
        g = torch.tensor([m[1] for m in mapping], device=self.device)
        for (gk, gv), (ck, cv) in zip(self.kv_caches, self.cpu_caches):
            gk[g] = ck[c].to(self.device, non_blocking=True)
            gv[g] = cv[c].to(self.device, non_blocking=True)

    def copy_blocks(self, copies: list[tuple[int, int]]) -> None:
        if not copies:
            return
        src = torch.tensor([s for s, _ in copies], device=self.device)
        dst = torch.tensor([d for _, d in copies], device=self.device)
        for k, v in self.kv_caches:
            k[dst] = k[src]
            v[dst] = v[src]

    # ---- forward ------------------------------------------------------------------------
    @torch.inference_mode()
    def execute(self, inputs: list[SeqInput]) -> list[torch.Tensor | None]:
        """Run one forward pass. Returns, per input (in input order), logits [num_logits, V] or None."""
        if not inputs:
            return []
        meta, ids, pos, lidx, order = build_inputs(inputs, self.block_size, self.device)
        logits = self.model(ids, pos, self.kv_caches, meta, lidx)
        results: list[torch.Tensor | None] = [None] * len(inputs)
        off = 0
        for i in order:
            k = inputs[i].num_logits
            if k:
                results[i] = logits[off:off + k]
                off += k
        return results
