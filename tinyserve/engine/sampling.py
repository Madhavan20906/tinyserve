"""Batched token sampling: greedy, temperature, top-k and top-p."""

from __future__ import annotations

import torch

from tinyserve.engine.sequence import SamplingParams


def filter_logits(logits: torch.Tensor, temperature: torch.Tensor, top_k: torch.Tensor,
                  top_p: torch.Tensor) -> torch.Tensor:
    """Apply temperature, top-k and top-p per row. logits: [N, V] fp32. Returns filtered logits."""
    logits = logits / temperature.clamp_min(1e-5)[:, None]
    V = logits.shape[-1]
    k = torch.where(top_k > 0, top_k.clamp_max(V), torch.full_like(top_k, V))
    need_topk = bool((k < V).any())
    need_topp = bool((top_p < 1.0).any())
    if not (need_topk or need_topp):
        return logits
    sorted_logits, idx = logits.sort(dim=-1, descending=True)
    ranks = torch.arange(V, device=logits.device)[None, :]
    remove = ranks >= k[:, None]
    if need_topp:
        probs = sorted_logits.softmax(-1)
        cum = probs.cumsum(-1)
        # Drop a token if the tokens ranked above it already reach top_p.
        remove |= (cum - probs) >= top_p[:, None]
    remove[:, 0] = False  # always keep the best token
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(1, idx, sorted_logits)


def probs_for(logits: torch.Tensor, params: list[SamplingParams]) -> torch.Tensor:
    """Probability distributions the sampler would draw from (one-hot for greedy rows)."""
    dev = logits.device
    temp = torch.tensor([max(p.temperature, 0.0) for p in params], device=dev, dtype=torch.float32)
    top_k = torch.tensor([p.top_k for p in params], device=dev)
    top_p = torch.tensor([p.top_p for p in params], device=dev, dtype=torch.float32)
    probs = filter_logits(logits, temp, top_k, top_p).softmax(-1)
    greedy = temp <= 0
    if greedy.any():
        onehot = torch.zeros_like(probs)
        onehot.scatter_(1, logits.argmax(-1, keepdim=True), 1.0)
        probs = torch.where(greedy[:, None], onehot, probs)
    return probs


def sample(logits: torch.Tensor, params: list[SamplingParams],
           generator: torch.Generator | None = None) -> torch.Tensor:
    """logits: [N, V] fp32 -> token ids [N]."""
    greedy_tokens = logits.argmax(-1)
    if all(p.greedy for p in params):
        return greedy_tokens
    probs = probs_for(logits, params)
    sampled = torch.multinomial(probs, 1, generator=generator).squeeze(1)
    greedy = torch.tensor([p.greedy for p in params], device=logits.device)
    return torch.where(greedy, greedy_tokens, sampled)
