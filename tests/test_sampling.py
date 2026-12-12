import torch

from tinyserve.engine.sampling import filter_logits, probs_for, sample
from tinyserve.engine.sequence import SamplingParams


def test_greedy_is_argmax():
    logits = torch.randn(4, 50)
    assert torch.equal(sample(logits, [SamplingParams()] * 4), logits.argmax(-1))


def test_top_k_one_and_tiny_top_p_are_greedy():
    logits = torch.randn(8, 50)
    g = torch.Generator().manual_seed(0)
    a = sample(logits, [SamplingParams(temperature=1.0, top_k=1)] * 8, g)
    b = sample(logits, [SamplingParams(temperature=1.0, top_p=1e-6)] * 8, g)
    assert torch.equal(a, logits.argmax(-1)) and torch.equal(b, logits.argmax(-1))


def test_top_p_keeps_smallest_nucleus():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    out = filter_logits(logits, torch.tensor([1.0]), torch.tensor([0]), torch.tensor([0.8]))
    kept = torch.isfinite(out[0]).tolist()
    assert kept == [True, True, False, False]


def test_mixed_batch_and_distribution():
    logits = torch.log(torch.tensor([[0.7, 0.2, 0.1]] * 2))
    params = [SamplingParams(), SamplingParams(temperature=1.0)]
    p = probs_for(logits, params)
    assert torch.allclose(p[0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(p[1], torch.tensor([0.7, 0.2, 0.1]), atol=1e-6)
    g = torch.Generator().manual_seed(0)
    counts = torch.zeros(3)
    for _ in range(4000):
        counts[sample(logits[1:], params[1:], g)[0]] += 1
    assert torch.allclose(counts / 4000, torch.tensor([0.7, 0.2, 0.1]), atol=0.03)
