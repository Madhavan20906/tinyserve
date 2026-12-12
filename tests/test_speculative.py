import pytest
import torch

from tinyserve.engine.sequence import SamplingParams
from tinyserve.spec.speculative import SpeculativeDecoder, rejection_sample

from conftest import make_engine, random_prompts

GREEDY = SamplingParams(max_tokens=30, ignore_eos=True)


def decoder(tiny_qwen, draft, k):
    _, model, cfg, _ = tiny_qwen
    dm, dcfg = draft if draft is not None else (None, None)
    return SpeculativeDecoder(model, cfg, dm, dcfg, k=k, block_size=4, num_blocks=512, max_model_len=256)


@pytest.mark.parametrize("k", [1, 3, 5])
def test_greedy_spec_equals_target_greedy(tiny_qwen, tiny_qwen_draft, k):
    _, model, cfg, _ = tiny_qwen
    prompts = random_prompts(5, seed=21)
    ref = [o.outputs[0] for o in make_engine(model, cfg).generate(prompts, GREEDY)]
    out, stats = decoder(tiny_qwen, tiny_qwen_draft, k).generate(prompts, GREEDY)
    assert out == ref
    assert stats.proposed > 0


def test_self_draft_accepts_everything(tiny_qwen):
    """With the target as its own draft every proposal is accepted: k+1 tokens per target pass."""
    _, model, cfg, _ = tiny_qwen
    prompts = random_prompts(3, seed=22)
    ref = [o.outputs[0] for o in make_engine(model, cfg).generate(prompts, GREEDY)]
    out, stats = decoder(tiny_qwen, (model, cfg), 4).generate(prompts, GREEDY)
    assert out == ref
    assert stats.acceptance_rate == 1.0


def test_k0_is_plain_decoding(tiny_qwen):
    _, model, cfg, _ = tiny_qwen
    prompts = random_prompts(3, seed=23)
    ref = [o.outputs[0] for o in make_engine(model, cfg).generate(prompts, GREEDY)]
    out, stats = decoder(tiny_qwen, None, 0).generate(prompts, GREEDY)
    assert out == ref
    assert stats.target_forwards == GREEDY.max_tokens  # one pass per token


def test_eos_and_max_tokens_respected(tiny_qwen, tiny_qwen_draft):
    out, _ = decoder(tiny_qwen, tiny_qwen_draft, 4).generate(random_prompts(4, seed=24),
                                                             SamplingParams(max_tokens=7, ignore_eos=True))
    assert all(len(o) == 7 for o in out)


def test_rejection_sampling_preserves_target_distribution():
    """The token that ends up in position 0 must be distributed as p, whatever q is."""
    g = torch.Generator().manual_seed(0)
    V = 6
    p = torch.tensor([0.05, 0.4, 0.1, 0.25, 0.15, 0.05])
    q = torch.tensor([0.3, 0.1, 0.3, 0.05, 0.05, 0.2])
    counts = torch.zeros(V)
    n = 40_000
    drafts = torch.multinomial(q, n, replacement=True, generator=g)
    for x in drafts.tolist():
        a, nxt = rejection_sample(torch.tensor([x]), q[None], torch.stack([p, p]), g)
        counts[x if a == 1 else nxt] += 1
    freq = counts / n
    assert torch.allclose(freq, p, atol=0.01), freq


def test_sampled_spec_runs_and_frees_blocks(tiny_qwen, tiny_qwen_draft):
    dec = decoder(tiny_qwen, tiny_qwen_draft, 3)
    out, stats = dec.generate(random_prompts(4, seed=25), SamplingParams(max_tokens=20, temperature=0.8,
                                                                        top_p=0.9, ignore_eos=True))
    assert all(len(o) == 20 for o in out)
    assert 0.0 <= stats.acceptance_rate <= 1.0
    assert dec.t_bm.gpu.num_free == 512 and dec.d_bm.gpu.num_free == 512
