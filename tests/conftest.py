import os
import tempfile

import pytest
import torch

from tinyserve.config import EngineConfig
from tinyserve.engine.llm_engine import LLMEngine
from tinyserve.model.loader import load_model
from tinyserve.tokenizer import ByteTokenizer

VOCAB = ByteTokenizer.vocab_size


def make_hf_model(kind: str = "qwen2", seed: int = 0, layers: int = 2, hidden: int = 64, heads: int = 4,
                  kv_heads: int = 2, tie: bool = False, rope_scaling: dict | None = None):
    """A small randomly initialised Hugging Face model. Every weight (biases and norm
    weights included) is drawn from N(0, 0.2^2) so that all loading paths are exercised
    and greedy decoding does not collapse onto one token."""
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(seed)
    common = dict(vocab_size=VOCAB, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=layers,
                  num_attention_heads=heads, num_key_value_heads=kv_heads, max_position_embeddings=1024,
                  tie_word_embeddings=tie, eos_token_id=ByteTokenizer.EOS, bos_token_id=ByteTokenizer.BOS)
    if kind == "qwen2":
        model = Qwen2ForCausalLM(Qwen2Config(**common))
    else:
        if rope_scaling is not None:
            common["rope_scaling"] = rope_scaling
            common["rope_theta"] = 500000.0
        model = LlamaForCausalLM(LlamaConfig(**common))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            else:
                p.normal_(0.0, 0.2)
    return model.eval()


def hf_greedy(hf, prompt: list[int], n: int) -> list[int]:
    ids = torch.tensor([prompt])
    out = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=n, min_new_tokens=n,
                      do_sample=False, eos_token_id=None, pad_token_id=ByteTokenizer.EOS)
    return out[0, len(prompt):].tolist()


def save_tmp(model) -> str:
    d = tempfile.mkdtemp(prefix="tinyserve-test-")
    model.save_pretrained(d)
    return d


@pytest.fixture(scope="session")
def tiny_qwen():
    hf = make_hf_model("qwen2", seed=0)
    path = save_tmp(hf)
    model, cfg = load_model(path, "cpu", torch.float32)
    return hf, model, cfg, path


@pytest.fixture(scope="session")
def tiny_qwen_draft():
    """A different random model with the same vocabulary, used as a speculative draft."""
    hf = make_hf_model("qwen2", seed=1, layers=1, hidden=32, heads=2, kv_heads=1)
    model, cfg = load_model(save_tmp(hf), "cpu", torch.float32)
    return model, cfg


def make_engine(model, cfg, **kw) -> LLMEngine:
    ecfg = EngineConfig(**{"block_size": 4, "num_gpu_blocks": 256, "max_model_len": 256,
                           "max_num_batched_tokens": 256, **kw})
    return LLMEngine(model, cfg, ecfg, ByteTokenizer(), "cpu", torch.float32)


def random_prompts(n: int, seed: int = 0, lo: int = 3, hi: int = 40) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        L = int(torch.randint(lo, hi, (1,), generator=g))
        out.append(torch.randint(0, 256, (L,), generator=g).tolist())
    return out


def triton_tests_enabled() -> bool:
    return torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"
