"""Print the README results tables from results/*.json (only numbers that were measured)."""

from __future__ import annotations

import glob
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")


def load(name):
    path = os.path.join(R, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def main() -> None:
    gpu = None
    tp = {}
    for path in sorted(glob.glob(os.path.join(R, "throughput-*.json"))):
        d = json.load(open(path))
        gpu = gpu or d["env"].get("gpu")
        tp[d["engine"]] = {r["batch_size"]: r["tokens_per_s"] for r in d["rows"]}
    print(f"GPU: {gpu}\n")
    if tp:
        sizes = sorted({b for v in tp.values() for b in v})
        print("| engine | " + " | ".join(f"bs={b}" for b in sizes) + " |")
        print("|---|" + "---|" * len(sizes))
        for eng, row in tp.items():
            print(f"| {eng} | " + " | ".join(f"{row[b]:.0f}" if b in row else "-" for b in sizes) + " |")
        best = "paged-triton" if "paged-triton" in tp else "paged"
        if best in tp:
            b = max(tp[best], key=tp[best].get)
            line = f"\nPeak {best}: {tp[best][b]:.0f} tok/s at batch {b}"
            if "hf" in tp:
                common = [x for x in tp["hf"] if x in tp[best]]
                if common:
                    x = max(common)
                    line += f"; {tp[best][x] / tp['hf'][x]:.2f}x HF generate at batch {x}"
            if "vllm" in tp and b in tp["vllm"]:
                line += f"; {100 * tp[best][b] / tp['vllm'][b]:.0f}% of vLLM at batch {b}"
            print(line)
    for name in ("parity-0.5b.json", "parity-1.5b.json", "parity-1.5b-triton.json"):
        d = load(name)
        if d:
            s = d["summary"]
            print(f"\nParity {name}: {s['exact_matches']}/{s['prompts']} prompts identical over {s['max_tokens']} tokens;"
                  f" mismatch top-2 gaps: {[round(g, 3) for g in s['mismatch_top2_gaps']]}")
    for path in sorted(glob.glob(os.path.join(R, "kv_waste-*.json"))):
        d = json.load(open(path))
        print(f"\n{os.path.basename(path)}: " + ", ".join(f"{k} {v['waste_pct']:.1f}% wasted"
                                                        for k, v in d["results"].items()))
    d = load("spec.json")
    if d:
        print("\n| batch | k | acceptance | tokens/target pass | speedup | identical |")
        print("|---|---|---|---|---|---|")
        for r in d["rows"]:
            print(f"| {r['batch_size']} | {r['k']} | {r['acceptance_rate']:.2f} | {r['tokens_per_target_forward']:.2f} |"
                  f" {r['speedup']:.2f}x | {r['identical_to_baseline']}/{r['num_seqs']} |")
    for path in sorted(glob.glob(os.path.join(R, "loadgen-*.json"))):
        s = json.load(open(path))["summary"]
        print(f"\n{os.path.basename(path)}: TTFT p50 {s['ttft_p50'] * 1000:.0f} ms / p99 {s['ttft_p99'] * 1000:.0f} ms, "
              f"TPOT p50 {s['tpot_p50'] * 1000:.1f} ms / p99 {s['tpot_p99'] * 1000:.1f} ms, "
              f"{s['succeeded']}/{s['requests']} ok")


if __name__ == "__main__":
    main()
