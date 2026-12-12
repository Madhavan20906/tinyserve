"""Speculative decoding: acceptance rate and speedup over target-only decoding.

    python -m bench.spec --target Qwen/Qwen2.5-1.5B-Instruct --draft Qwen/Qwen2.5-0.5B-Instruct

The baseline is the same decoder with k=0 (target alone, same kernels, same batch), so the
speedup isolates the effect of speculation. Greedy outputs of the two runs are compared
and the number of identical sequences is reported.
"""

from __future__ import annotations

import argparse

import torch

from bench.common import save_result, sync
from bench.prompts import parity_prompts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--draft", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 16])
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--triton", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float16")
    args = ap.parse_args()

    from tinyserve.engine.sequence import SamplingParams
    from tinyserve.model.loader import load_model, resolve_model_path
    from tinyserve.spec.speculative import SpeculativeDecoder
    from tinyserve.tokenizer import HFTokenizer

    dtype = getattr(torch, args.dtype)
    tpath, dpath = resolve_model_path(args.target), resolve_model_path(args.draft)
    target, tcfg = load_model(tpath, args.device, dtype)
    draft, dcfg = load_model(dpath, args.device, dtype)
    tok = HFTokenizer(tpath)
    texts = parity_prompts(64)
    prompts = [tok.apply_chat_template([{"role": "user", "content": t}]) for t in texts]
    params = SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature, ignore_eos=True)

    def run(k, batch):
        dec = SpeculativeDecoder(target, tcfg, draft if k else None, dcfg if k else None, k=k, block_size=16,
                                 num_blocks=4096, device=args.device, dtype=dtype, use_triton=args.triton,
                                 eos_token_ids=tok.eos_token_ids)
        dec.generate(batch[:1], SamplingParams(max_tokens=4, ignore_eos=True))  # warm-up
        sync()
        return dec.generate(batch, params)

    rows = []
    for bsz in args.batch_sizes:
        batch = prompts[:bsz]
        base_out, base = run(0, batch)
        print(f"batch {bsz} k=0: {base.as_dict()['tokens_per_s']:.1f} tok/s")
        for k in args.k:
            out, st = run(k, batch)
            d = st.as_dict()
            row = {"batch_size": bsz, "k": k, **d, "baseline_tokens_per_s": base.as_dict()["tokens_per_s"],
                   "speedup": d["tokens_per_s"] / base.as_dict()["tokens_per_s"],
                   "identical_to_baseline": sum(a == b for a, b in zip(out, base_out)), "num_seqs": len(batch)}
            print({k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in row.items()
                   if k_ != "per_round_accepts"})
            rows.append(row)
    save_result("spec", {"target": args.target, "draft": args.draft, "temperature": args.temperature, "rows": rows})


if __name__ == "__main__":
    main()
