"""Triton kernels vs PyTorch (SDPA and eager) on a GPU.

    python -m bench.kernels            # shapes of Qwen2.5-0.5B and 1.5B
"""

from __future__ import annotations

import argparse

import torch

from bench.common import save_result

SHAPES = {  # name: (hidden, q heads, kv heads, head_dim)
    "qwen2.5-0.5b": (896, 14, 2, 64),
    "qwen2.5-1.5b": (1536, 12, 2, 128),
}


def bench(fn) -> float:
    import triton.testing

    return triton.testing.do_bench(fn, warmup=25, rep=100)  # milliseconds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--block-size", type=int, default=16)
    args = ap.parse_args()
    assert torch.cuda.is_available(), "kernel benchmarks need a CUDA GPU"
    from tinyserve.attention import paged_decode_attention_eager, paged_decode_attention_ref
    from tinyserve.kernels.paged_attention import paged_attention_decode
    from tinyserve.kernels.rmsnorm import rmsnorm
    from tinyserve.kernels.rope import rope_inplace
    from tinyserve.model.layers import RMSNorm, RotaryEmbedding

    dev, dt = "cuda", torch.float16
    rows = []
    for name, (hidden, hq, hkv, hd) in SHAPES.items():
        # RMSNorm with residual add, over a range of token counts.
        norm = RMSNorm(hidden).to(dev, dt)
        for T in [1, 16, 256, 2048, 8192]:
            x = torch.randn(T, hidden, device=dev, dtype=dt)
            r = torch.randn_like(x)
            t_torch = bench(lambda: norm(x, r.clone()))
            t_triton = bench(lambda: rmsnorm(x, norm.weight, norm.eps, r.clone()))
            t_clone = bench(lambda: r.clone())  # both sides pay for the clone; subtract it
            rows.append({"kernel": "add_rmsnorm", "model": name, "tokens": T,
                         "torch_ms": t_torch - t_clone, "triton_ms": t_triton - t_clone})
        # RoPE on q and k.
        rot = RotaryEmbedding(hd, 32768, 1_000_000.0)
        rot.build_cache(dev)
        for T in [1, 16, 256, 2048, 8192]:
            q = torch.randn(T, hq, hd, device=dev, dtype=dt)
            k = torch.randn(T, hkv, hd, device=dev, dtype=dt)
            pos = torch.randint(0, 32768, (T,), device=dev)
            t_torch = bench(lambda: rot(pos, q, k))
            t_triton = bench(lambda: rope_inplace(q, k, pos, rot.cos, rot.sin))
            rows.append({"kernel": "rope", "model": name, "tokens": T, "torch_ms": t_torch, "triton_ms": t_triton})
        # Paged decode attention.
        bs = args.block_size
        for B in [1, 8, 32, 64]:
            for ctx in [128, 512, 2048]:
                nblocks = B * (ctx // bs) + 8
                kc = torch.randn(nblocks, bs, hkv, hd, device=dev, dtype=dt)
                vc = torch.randn_like(kc)
                perm = torch.randperm(nblocks, device=dev)[: B * (ctx // bs)]
                bt = perm.view(B, ctx // bs).to(torch.int32)
                cl = torch.full((B,), ctx, device=dev, dtype=torch.int32)
                q = torch.randn(B, hq, hd, device=dev, dtype=dt)
                scale = hd ** -0.5
                t_triton = bench(lambda: paged_attention_decode(q, kc, vc, bt, cl, scale))
                t_sdpa = bench(lambda: paged_decode_attention_ref(q, kc, vc, bt, cl, scale, ctx))
                t_eager = bench(lambda: paged_decode_attention_eager(q, kc, vc, bt, cl, scale))
                rows.append({"kernel": "paged_decode", "model": name, "batch": B, "context": ctx,
                             "triton_ms": t_triton, "torch_sdpa_ms": t_sdpa, "torch_eager_ms": t_eager})
    for r in rows:
        print(r)
    save_result("kernels", {"rows": rows})


if __name__ == "__main__":
    main()
