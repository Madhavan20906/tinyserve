"""Turn results/*.json into PNG plots under docs/plots/.

    python -m bench.plot
"""

from __future__ import annotations

import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from bench.common import RESULTS_DIR  # noqa: E402

OUT = os.path.join(os.path.dirname(RESULTS_DIR), "docs", "plots")


def load(pattern):
    out = {}
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, pattern))):
        with open(path) as f:
            out[os.path.basename(path)[:-5]] = json.load(f)
    return out


def plot_throughput():
    runs = load("throughput-*.json")
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, r in runs.items():
        rows = r["rows"]
        ax.plot([x["batch_size"] for x in rows], [x["tokens_per_s"] for x in rows], marker="o", label=r["engine"])
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size (concurrent requests)")
    ax.set_ylabel("output tokens / s")
    any_r = next(iter(runs.values()))
    ax.set_title(f"Throughput, {any_r['model']} ({any_r['input_len']} in / {any_r['output_len']} out)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "throughput.png"), dpi=150)


def plot_kernels():
    runs = load("kernels.json")
    if not runs:
        return
    rows = runs["kernels"]["rows"]
    models = sorted({r["model"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for kernel, ax in zip(["add_rmsnorm", "rope"], axes[:2]):
        for m in models:
            rs = [r for r in rows if r["kernel"] == kernel and r["model"] == m]
            ax.plot([r["tokens"] for r in rs], [r["torch_ms"] / r["triton_ms"] for r in rs], marker="o", label=m)
        ax.axhline(1.0, color="gray", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("tokens")
        ax.set_ylabel("speedup over PyTorch")
        ax.set_title(kernel)
        ax.legend()
    ax = axes[2]
    for m in models:
        rs = [r for r in rows if r["kernel"] == "paged_decode" and r["model"] == m and r["context"] == 2048]
        ax.plot([r["batch"] for r in rs], [r["torch_sdpa_ms"] / r["triton_ms"] for r in rs], marker="o",
                label=f"{m} vs SDPA")
        ax.plot([r["batch"] for r in rs], [r["torch_eager_ms"] / r["triton_ms"] for r in rs], marker="x",
                ls="--", label=f"{m} vs eager")
    ax.axhline(1.0, color="gray", lw=0.8)
    ax.set_xlabel("batch (context 2048)")
    ax.set_ylabel("speedup")
    ax.set_title("paged decode attention")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "kernels.png"), dpi=150)


def plot_kv_waste():
    runs = load("kv_waste-*.json")
    for name, r in runs.items():
        res = r["results"]
        fig, ax = plt.subplots(figsize=(6, 4))
        labels = list(res)
        ax.bar(labels, [res[k]["waste_pct"] for k in labels])
        ax.set_ylabel("% of reserved KV slots unused")
        ax.set_title(f"KV memory waste ({name})")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=150)


def plot_spec():
    runs = load("spec.json")
    if not runs:
        return
    rows = runs["spec"]["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for b in sorted({r["batch_size"] for r in rows}):
        rs = [r for r in rows if r["batch_size"] == b]
        axes[0].plot([r["k"] for r in rs], [r["speedup"] for r in rs], marker="o", label=f"batch {b}")
        axes[1].plot([r["k"] for r in rs], [r["acceptance_rate"] for r in rs], marker="o", label=f"batch {b}")
    axes[0].axhline(1.0, color="gray", lw=0.8)
    axes[0].set_xlabel("k (draft tokens per round)")
    axes[0].set_ylabel("speedup over target alone")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("acceptance rate")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "spec.png"), dpi=150)


def plot_memory():
    runs = load("loadgen-*.json")
    for name, r in runs.items():
        s = r.get("metrics_samples") or []
        key = "cuda_memory_allocated" if s and "cuda_memory_allocated" in s[0] else "max_rss_kb"
        if not s or key not in s[0]:
            continue
        t0 = s[0]["t"]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        scale = 2**30 if key == "cuda_memory_allocated" else 2**20
        ax.plot([(x["t"] - t0) / 60 for x in s], [x[key] / scale for x in s])
        ax.set_xlabel("minutes")
        ax.set_ylabel("GiB" if key == "cuda_memory_allocated" else "GiB (max RSS)")
        ax.set_title(f"Memory under sustained load ({name})")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, f"memory-{name}.png"), dpi=150)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for fn in (plot_throughput, plot_kernels, plot_kv_waste, plot_spec, plot_memory):
        fn()
    print(f"plots in {OUT}")


if __name__ == "__main__":
    main()
