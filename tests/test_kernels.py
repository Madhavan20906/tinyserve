"""Triton kernels against PyTorch references, at fp16 tolerance.

Runs on a CUDA GPU, or on CPU through Triton's interpreter:
    TRITON_INTERPRET=1 pytest tests/test_kernels.py
"""

import pytest
import torch

from conftest import make_engine, random_prompts, triton_tests_enabled

pytestmark = pytest.mark.skipif(not triton_tests_enabled(),
                                reason="needs CUDA or TRITON_INTERPRET=1")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPES = [torch.float16, torch.float32]
TOL = {torch.float16: dict(atol=2e-2, rtol=2e-2), torch.float32: dict(atol=1e-4, rtol=1e-4)}


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("hidden", [64, 896, 1536])
@pytest.mark.parametrize("with_residual", [False, True])
def test_rmsnorm(dtype, hidden, with_residual):
    from tinyserve.kernels.rmsnorm import rmsnorm
    from tinyserve.model.layers import RMSNorm

    torch.manual_seed(0)
    norm = RMSNorm(hidden).to(DEV, dtype)
    norm.weight.data.normal_(1.0, 0.1)
    x = torch.randn(17, hidden, device=DEV, dtype=dtype)
    r = torch.randn(17, hidden, device=DEV, dtype=dtype)
    if with_residual:
        ref_out, ref_res = norm(x.clone(), r.clone())
        out, res = rmsnorm(x.clone(), norm.weight, norm.eps, r.clone())
        torch.testing.assert_close(res, ref_res, **TOL[dtype])
    else:
        ref_out = norm(x.clone())
        out = rmsnorm(x.clone(), norm.weight, norm.eps)
    torch.testing.assert_close(out, ref_out, **TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("heads,kv_heads,head_dim", [(14, 2, 64), (12, 2, 128), (4, 4, 32)])
def test_rope(dtype, heads, kv_heads, head_dim):
    from tinyserve.kernels.rope import rope_inplace
    from tinyserve.model.layers import RotaryEmbedding

    torch.manual_seed(0)
    rot = RotaryEmbedding(head_dim, 4096, 1_000_000.0)
    rot.build_cache(DEV)
    q = torch.randn(23, heads, head_dim, device=DEV, dtype=dtype)
    k = torch.randn(23, kv_heads, head_dim, device=DEV, dtype=dtype)
    pos = torch.randint(0, 4096, (23,), device=DEV)
    rq, rk = rot(pos, q.clone(), k.clone())
    q2, k2 = q.clone(), k.clone()
    rope_inplace(q2, k2, pos, rot.cos, rot.sin)
    torch.testing.assert_close(q2, rq, **TOL[dtype])
    torch.testing.assert_close(k2, rk, **TOL[dtype])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("heads,kv_heads,head_dim", [(14, 2, 64), (12, 2, 128), (4, 4, 32), (8, 1, 64)])
@pytest.mark.parametrize("block_size", [8, 16])
def test_paged_decode_attention(dtype, heads, kv_heads, head_dim, block_size):
    from tinyserve.attention import paged_decode_attention_eager, paged_decode_attention_ref
    from tinyserve.kernels.paged_attention import paged_attention_decode

    torch.manual_seed(0)
    num_blocks, B = 64, 5
    kc = torch.randn(num_blocks, block_size, kv_heads, head_dim, device=DEV, dtype=dtype)
    vc = torch.randn_like(kc)
    ctx = torch.tensor([1, block_size, block_size + 1, 3 * block_size - 2, 70], dtype=torch.int32, device=DEV)
    max_blocks = int((ctx.max() + block_size - 1) // block_size)
    # Random, non-contiguous block tables.
    bt = torch.stack([torch.randperm(num_blocks)[:max_blocks] for _ in range(B)]).to(DEV, torch.int32)
    q = torch.randn(B, heads, head_dim, device=DEV, dtype=dtype)
    scale = head_dim ** -0.5
    out = paged_attention_decode(q, kc, vc, bt, ctx, scale)
    ref = paged_decode_attention_ref(q.float(), kc.float(), vc.float(), bt, ctx, scale)
    eager = paged_decode_attention_eager(q.float(), kc.float(), vc.float(), bt, ctx, scale)
    torch.testing.assert_close(ref, eager, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out.float(), ref, **TOL[dtype])


def test_engine_with_triton_matches_torch(tiny_qwen):
    """End to end: the engine with all three kernels switched on produces the same greedy tokens."""
    from tinyserve.engine.sequence import SamplingParams

    _, model, cfg, _ = tiny_qwen
    prompts = random_prompts(4, seed=11)
    params = SamplingParams(max_tokens=12, ignore_eos=True)
    ref = [o.outputs[0] for o in make_engine(model, cfg).generate(prompts, params)]
    eng = make_engine(model, cfg, use_triton=True)
    try:
        got = [o.outputs[0] for o in eng.generate(prompts, params)]
    finally:
        model.set_use_triton(False)
    assert got == ref
