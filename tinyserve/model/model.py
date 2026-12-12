"""The full decoder-only language model."""

from __future__ import annotations

import torch
import torch.nn as nn

from tinyserve.attention import AttentionMetadata
from tinyserve.config import ModelConfig
from tinyserve.model.layers import DecoderLayer, RMSNorm


class TransformerLM(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def set_use_triton(self, enabled: bool) -> None:
        """Switch RMSNorm, RoPE and decode attention to the Triton kernels."""
        for m in self.modules():
            if hasattr(m, "use_triton"):
                m.use_triton = enabled
            if hasattr(m, "rotary"):
                m.rotary.use_triton = enabled

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor,
                kv_caches: list[tuple[torch.Tensor, torch.Tensor]], meta: AttentionMetadata,
                logits_indices: torch.Tensor | None = None) -> torch.Tensor:
        """input_ids/positions: [T]. Returns fp32 logits for `logits_indices` (all tokens if None)."""
        h = self.embed_tokens(input_ids)
        residual = None
        for layer, kv in zip(self.layers, kv_caches):
            h, residual = layer(positions, h, residual, kv, meta)
        h, _ = self.norm(h, residual)
        if logits_indices is not None:
            h = h[logits_indices]
        return self.lm_head(h).float()
