"""The from-scratch model must reproduce Hugging Face transformers exactly (fp32, CPU)."""

import pytest
import torch

from tinyserve.engine.model_runner import SeqInput
from tinyserve.engine.sequence import SamplingParams
from tinyserve.model.loader import load_model

from conftest import hf_greedy, make_engine, make_hf_model, random_prompts, save_tmp

LLAMA3_SCALING = {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                  "original_max_position_embeddings": 64}

CASES = [
    dict(kind="qwen2"),
    dict(kind="qwen2", tie=True),
    dict(kind="llama"),
    dict(kind="llama", rope_scaling=LLAMA3_SCALING, heads=8, kv_heads=2),
    dict(kind="llama", heads=4, kv_heads=4),  # plain multi-head attention
]


@pytest.fixture(scope="module", params=range(len(CASES)), ids=lambda i: str(CASES[i]))
def pair(request):
    hf = make_hf_model(seed=request.param, **CASES[request.param])
    model, cfg = load_model(save_tmp(hf), "cpu", torch.float32)
    return hf, model, cfg


def test_prefill_logits_match(pair):
    hf, model, cfg = pair
    ids = torch.randint(0, 256, (1, 50))
    with torch.no_grad():
        ref = hf(ids).logits[0]
    eng = make_engine(model, cfg)
    blocks = list(range(13))
    got = eng.runner.execute([SeqInput(ids[0].tolist(), 0, blocks, num_logits=50)])[0]
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("chunk", [256, 7])
def test_greedy_tokens_match_hf_generate(pair, chunk):
    hf, model, cfg = pair
    eng = make_engine(model, cfg, max_num_batched_tokens=chunk, max_model_len=128)
    prompts = random_prompts(6, seed=3)
    outs = eng.generate(prompts, SamplingParams(max_tokens=40, ignore_eos=True))
    for p, o in zip(prompts, outs):
        ref = hf_greedy(hf, p, 40)
        assert o.outputs[0] == ref
    eng.block_manager.check_no_leaks()
    assert eng.block_manager.gpu.num_free == eng.runner.num_gpu_blocks


def test_outputs_vary(tiny_qwen):
    """Guard against a degenerate test model that emits one token forever."""
    _, model, cfg, _ = tiny_qwen
    eng = make_engine(model, cfg)
    out = eng.generate([random_prompts(1)[0]], SamplingParams(max_tokens=40, ignore_eos=True))[0]
    assert len(set(out.outputs[0])) > 5
