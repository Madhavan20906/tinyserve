"""KV-cache memory wasted by the naive cache vs the paged cache, on a request trace.

Runs anywhere (no model, no GPU): it replays the trace through the real BlockManager.

    python -m bench.kv_waste --max-model-len 2048 --block-size 16

* naive: every running sequence reserves a contiguous max_model_len slab.
* paged: a sequence holds ceil(tokens / block_size) blocks; waste is the unused tail
  of its last block. With n>1 parallel samples, prompt blocks are also shared.
Waste = reserved slots that hold no token, measured at the end of every request
(the moment its reservation is largest), averaged over requests.
"""

from __future__ import annotations

import argparse
import random

from bench.common import save_result
from tinyserve.kv.block_manager import BlockManager


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-requests", type=int, default=1000)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--block-size", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--prompt-len", type=int, nargs=2, default=[32, 1024], help="uniform range")
    ap.add_argument("--output-len", type=int, nargs=2, default=[16, 512], help="uniform range")
    ap.add_argument("--n", type=int, default=1, help="parallel samples per request")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    trace = []
    for _ in range(args.num_requests):
        p = rng.randint(*args.prompt_len)
        o = min(rng.randint(*args.output_len), args.max_model_len - p)
        trace.append((p, o))

    used = sum(args.n * (p + o) for p, o in trace)
    naive_reserved = sum(args.n * args.max_model_len for _ in trace)
    results = {"naive": {"reserved_slots": naive_reserved, "used_slots": used,
                         "waste_pct": 100 * (naive_reserved - used) / naive_reserved}}
    for bs in args.block_size:
        reserved = 0
        for i, (p, o) in enumerate(trace):
            bm = BlockManager(10**6, bs)
            bm.append_slots(0, 0, p)
            for c in range(1, args.n):
                bm.fork(0, c)
            for c in range(args.n):
                for t in range(p, p + o):
                    bm.append_slots(c, t, 1)
            reserved += (10**6 - bm.gpu.num_free) * bs
        # With sharing, `used` counts the shared prompt once per sample while it is stored once.
        stored = sum(p + args.n * o for p, o in trace)
        results[f"paged_bs{bs}"] = {"reserved_slots": reserved, "used_slots": stored,
                                    "waste_pct": 100 * (reserved - stored) / reserved,
                                    "memory_vs_naive_pct": 100 * reserved / naive_reserved}
    for k, v in results.items():
        print(f"{k:12s} waste {v['waste_pct']:6.2f}%   reserved {v['reserved_slots']:>12,d} slots")
    save_result(f"kv_waste-n{args.n}", {"args": vars(args), "results": results})


if __name__ == "__main__":
    main()
