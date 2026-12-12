"""Load Hugging Face safetensors checkpoints into TransformerLM."""

from __future__ import annotations

import glob
import os
import re

import torch
from safetensors import safe_open

from tinyserve.config import ModelConfig
from tinyserve.model.model import TransformerLM

_LAYER_RE = re.compile(r"model\.layers\.(\d+)\.(.+)")


def resolve_model_path(name_or_path: str) -> str:
    if os.path.isdir(name_or_path):
        return name_or_path
    from huggingface_hub import snapshot_download

    return snapshot_download(name_or_path, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])


def _target(model: TransformerLM, cfg: ModelConfig, name: str):
    """Map a HF parameter name to (destination tensor, row slice or None)."""
    if name == "model.embed_tokens.weight":
        return model.embed_tokens.weight, None
    if name == "model.norm.weight":
        return model.norm.weight, None
    if name == "lm_head.weight":
        return model.lm_head.weight, None
    m = _LAYER_RE.fullmatch(name)
    if m is None:
        return None, None
    layer = model.layers[int(m.group(1))]
    rest = m.group(2)
    q, kv, inter = cfg.q_size, cfg.kv_size, cfg.intermediate_size
    attn, mlp = layer.self_attn, layer.mlp
    table = {
        "self_attn.q_proj": (attn.qkv_proj, slice(0, q)),
        "self_attn.k_proj": (attn.qkv_proj, slice(q, q + kv)),
        "self_attn.v_proj": (attn.qkv_proj, slice(q + kv, q + 2 * kv)),
        "self_attn.o_proj": (attn.o_proj, None),
        "mlp.gate_proj": (mlp.gate_up_proj, slice(0, inter)),
        "mlp.up_proj": (mlp.gate_up_proj, slice(inter, 2 * inter)),
        "mlp.down_proj": (mlp.down_proj, None),
    }
    if rest == "input_layernorm.weight":
        return layer.input_layernorm.weight, None
    if rest == "post_attention_layernorm.weight":
        return layer.post_attention_layernorm.weight, None
    module_name, _, pname = rest.rpartition(".")
    if module_name in table:
        mod, rows = table[module_name]
        return getattr(mod, pname), rows
    return None, None


@torch.no_grad()
def load_model(name_or_path: str, device: str | torch.device = "cpu",
               dtype: torch.dtype = torch.float16) -> tuple[TransformerLM, ModelConfig]:
    path = resolve_model_path(name_or_path)
    cfg = ModelConfig.from_pretrained(path)
    with torch.device("meta"):
        model = TransformerLM(cfg)
    model = model.to_empty(device=device).to(dtype)
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight

    expected = {id(p): n for n, p in model.named_parameters()}
    filled: dict[int, int] = {}  # param id -> rows filled
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {path}")
    for fname in files:
        with safe_open(fname, framework="pt", device="cpu") as f:
            for name in f.keys():
                if cfg.tie_word_embeddings and name == "lm_head.weight":
                    continue
                dst, rows = _target(model, cfg, name)
                if dst is None:
                    continue  # e.g. rotary inv_freq buffers in old checkpoints
                src = f.get_tensor(name).to(dtype)
                if rows is None:
                    dst.copy_(src)
                    filled[id(dst)] = dst.shape[0]
                else:
                    dst[rows].copy_(src)
                    filled[id(dst)] = filled.get(id(dst), 0) + (rows.stop - rows.start)
    missing = [n for pid, n in expected.items() if filled.get(pid, 0) != dict(model.named_parameters())[n].shape[0]]
    if missing:
        raise RuntimeError(f"weights missing from checkpoint: {missing[:8]}")
    model.eval()
    for layer in model.layers:
        layer.self_attn.rotary.build_cache(device)
    return model, cfg
