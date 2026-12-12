"""Configuration objects for the model and the engine."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelConfig:
    """Architecture of a Llama-style decoder (covers Llama 3.x and Qwen2/2.5)."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    rope_scaling: dict[str, Any] | None = None
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    eos_token_ids: list[int] = field(default_factory=list)
    model_type: str = "llama"

    @property
    def q_size(self) -> int:
        return self.num_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_kv_heads * self.head_dim

    def kv_bytes_per_token(self, dtype_bytes: int = 2) -> int:
        """2 (K and V) x layers x kv_heads x head_dim x bytes."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * dtype_bytes

    @classmethod
    def from_hf_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        model_type = d.get("model_type", "llama")
        if model_type not in ("llama", "qwen2"):
            raise ValueError(f"unsupported model_type {model_type!r} (expected llama or qwen2)")
        num_heads = d["num_attention_heads"]
        head_dim = d.get("head_dim") or d["hidden_size"] // num_heads

        # transformers >= 5 moves rope settings into `rope_parameters`.
        rope_params = d.get("rope_parameters") or {}
        rope_theta = d.get("rope_theta", rope_params.get("rope_theta", 10000.0))
        rope_scaling = d.get("rope_scaling")
        if rope_scaling is None and rope_params.get("rope_type", "default") != "default":
            rope_scaling = rope_params
        if rope_scaling is not None:
            rtype = rope_scaling.get("rope_type", rope_scaling.get("type", "default"))
            if rtype == "default":
                rope_scaling = None
            elif rtype != "llama3":
                raise ValueError(f"unsupported rope scaling type {rtype!r}")

        eos = d.get("eos_token_id")
        if eos is None:
            eos_ids: list[int] = []
        elif isinstance(eos, int):
            eos_ids = [eos]
        else:
            eos_ids = list(eos)

        # Qwen2 always has a bias on q/k/v; Llama exposes it as `attention_bias`.
        attention_bias = True if model_type == "qwen2" else bool(d.get("attention_bias", False))
        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_layers=d["num_hidden_layers"],
            num_heads=num_heads,
            num_kv_heads=d.get("num_key_value_heads", num_heads),
            head_dim=head_dim,
            rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            rope_theta=float(rope_theta),
            rope_scaling=rope_scaling,
            max_position_embeddings=d.get("max_position_embeddings", 32768),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", False)),
            attention_bias=attention_bias,
            eos_token_ids=eos_ids,
            model_type=model_type,
        )

    @classmethod
    def from_pretrained(cls, path: str) -> "ModelConfig":
        with open(os.path.join(path, "config.json")) as f:
            return cls.from_hf_dict(json.load(f))


@dataclass
class EngineConfig:
    """Knobs for memory, batching and scheduling."""

    block_size: int = 16
    # Number of KV blocks on the accelerator. None = size from free memory (CUDA) or 1024 (CPU).
    num_gpu_blocks: int | None = None
    gpu_memory_utilization: float = 0.85
    # Blocks of CPU swap space for preemption by swapping (0 disables swapping).
    num_cpu_blocks: int = 0
    max_num_seqs: int = 64
    max_num_batched_tokens: int = 2048
    max_model_len: int = 2048
    enable_chunked_prefill: bool = True
    preemption_mode: str = "recompute"  # "recompute" or "swap"
    # "continuous" = iteration-level scheduling, "static" = classic request-level batching.
    scheduling_policy: str = "continuous"
    use_triton: bool = False
    watermark: float = 0.01

    def __post_init__(self) -> None:
        if self.preemption_mode not in ("recompute", "swap"):
            raise ValueError("preemption_mode must be 'recompute' or 'swap'")
        if self.scheduling_policy not in ("continuous", "static"):
            raise ValueError("scheduling_policy must be 'continuous' or 'static'")
        if not self.enable_chunked_prefill and self.max_num_batched_tokens < self.max_model_len:
            raise ValueError(
                "without chunked prefill, max_num_batched_tokens must be >= max_model_len "
                "so that every prompt fits in one step"
            )

    @classmethod
    def naive(cls, max_num_seqs: int, max_model_len: int, **kw: Any) -> "EngineConfig":
        """The week-2 baseline: one contiguous max_model_len KV slab per sequence + static batching.

        A contiguous per-sequence cache is exactly a paged cache whose block size is
        max_model_len, so the baseline reuses the same code and only the allocation
        granularity and the scheduling policy differ.
        """
        return cls(
            block_size=max_model_len,
            num_gpu_blocks=max_num_seqs,
            max_num_seqs=max_num_seqs,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_seqs * max_model_len,
            enable_chunked_prefill=False,
            scheduling_policy="static",
            use_triton=False,
            watermark=0.0,
            **kw,
        )
