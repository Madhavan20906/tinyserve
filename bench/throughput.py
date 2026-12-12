"""Offline generation throughput (output tokens/s) against batch size.

One engine per process, so memory left behind by one engine cannot affect another:

    python -m bench.throughput --engine paged --model Qwen/Qwen2.5-1.5B-Instruct
    python -m bench.throughput --engine paged --triton ...
    python -m bench.throughput --engine naive ...
    python -m bench.throughput --engine hf ...
    python -m bench.throughput --engine vllm ...   (needs `pip install vllm`)

Every request has exactly --input-len prompt tokens and generates exactly --output-len
tokens (EOS ignored), so all engines do the same work.
"""

from __future__ import annotations

import argparse
import time

import torch

from bench.common import percentile, save_result, sync, synthetic_prompts


def run_tinyserve(args, batch_sizes, prompts_for):
    from tinyserve import EngineConfig, LLMEngine, SamplingParams
    from tinyserve.model.loader import load_model, resolve_model_path

    path = resolve_model_path(args.model)
    model, cfg = load_model(path, args.device, getattr(torch, args.dtype))
    max_len = args.input_len + args.output_len
    rows = []
    for bs in batch_sizes:
        if args.engine == "naive":
            ecfg = EngineConfig.naive(max_num_seqs=bs, max_model_len=args.max_model_len)
        else:
            ecfg = EngineConfig(block_size=args.block_size, max_num_seqs=bs,
                                max_num_batched_tokens=max(args.max_num_batched_tokens, args.input_len),
                                max_model_len=max(args.max_model_len, max_len), use_triton=args.triton,
                                gpu_memory_utilization=args.gpu_memory_utilization)
        eng = LLMEngine(model, cfg, ecfg, None, args.device, getattr(torch, args.dtype))
        params = SamplingParams(max_tokens=args.output_len, ignore_eos=True)
        eng.generate(prompts_for(min(bs, 2), seed=99), SamplingParams(max_tokens=4, ignore_eos=True))  # warm-up
        prompts = prompts_for(bs * args.waves)
        sync()
        t0 = time.perf_counter()
        outs = eng.generate(prompts, params)
        sync()
        dt = time.perf_counter() - t0
        n_out = sum(len(o.outputs[0]) for o in outs)
        ttft = [o.first_token_time - o.arrival_time for o in outs]
        tpot = [(o.token_times[0][-1] - o.token_times[0][0]) / max(1, len(o.token_times[0]) - 1) for o in outs]
        row = {"batch_size": bs, "requests": len(prompts), "seconds": dt, "output_tokens": n_out,
               "tokens_per_s": n_out / dt, "ttft_p50": percentile(ttft, 50), "ttft_p99": percentile(ttft, 99),
               "tpot_p50": percentile(tpot, 50), "tpot_p99": percentile(tpot, 99),
               "kv_blocks": eng.runner.num_gpu_blocks, "block_size": eng.cfg.block_size,
               "kv_cache_gib": eng.runner.kv_cache_bytes() / 2**30,
               "preemptions": eng.scheduler.num_preemptions, "max_running": eng.stats["max_running"]}
        print(row)
        rows.append(row)
        del eng
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


def run_hf(args, batch_sizes, prompts_for):
    from transformers import AutoModelForCausalLM

    from tinyserve.model.loader import resolve_model_path

    model = AutoModelForCausalLM.from_pretrained(resolve_model_path(args.model), dtype=getattr(torch, args.dtype))
    model = model.to(args.device).eval()
    rows = []
    for bs in batch_sizes:
        ids = torch.tensor(prompts_for(bs), device=args.device)
        mask = torch.ones_like(ids)
        kw = dict(attention_mask=mask, max_new_tokens=args.output_len, min_new_tokens=args.output_len,
                  do_sample=False, pad_token_id=0)
        model.generate(ids[:1], **{**kw, "attention_mask": mask[:1], "max_new_tokens": 4, "min_new_tokens": 4})
        total, t_all = 0, 0.0
        for _ in range(args.waves):
            sync()
            t0 = time.perf_counter()
            out = model.generate(ids, **kw)
            sync()
            t_all += time.perf_counter() - t0
            total += (out.shape[1] - ids.shape[1]) * bs
        row = {"batch_size": bs, "requests": bs * args.waves, "seconds": t_all, "output_tokens": total,
               "tokens_per_s": total / t_all}
        print(row)
        rows.append(row)
    return rows


def run_vllm(args, batch_sizes, prompts_for):
    from vllm import LLM
    from vllm import SamplingParams as VSP

    from tinyserve.model.loader import resolve_model_path

    llm = LLM(model=resolve_model_path(args.model), dtype=args.dtype,
              gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=max(args.max_model_len, args.input_len + args.output_len), seed=0)
    params = VSP(max_tokens=args.output_len, ignore_eos=True, temperature=0.0)
    rows = []
    for bs in batch_sizes:
        prompts = [{"prompt_token_ids": p} for p in prompts_for(bs * args.waves)]
        llm.generate(prompts[:1], VSP(max_tokens=4, ignore_eos=True), use_tqdm=False)
        # Limit concurrency to `bs` by submitting waves of bs requests.
        t0 = time.perf_counter()
        n_out = 0
        for w in range(args.waves):
            outs = llm.generate(prompts[w * bs:(w + 1) * bs], params, use_tqdm=False)
            n_out += sum(len(o.outputs[0].token_ids) for o in outs)
        dt = time.perf_counter() - t0
        row = {"batch_size": bs, "requests": len(prompts), "seconds": dt, "output_tokens": n_out,
               "tokens_per_s": n_out / dt}
        print(row)
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["paged", "naive", "hf", "vllm"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--input-len", type=int, default=256)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--waves", type=int, default=2, help="batches of requests per batch size")
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--triton", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    from tinyserve.config import ModelConfig
    from tinyserve.model.loader import resolve_model_path

    vocab = ModelConfig.from_pretrained(resolve_model_path(args.model)).vocab_size

    def prompts_for(n, seed=0):
        return synthetic_prompts(n, args.input_len, vocab, seed)

    fn = {"paged": run_tinyserve, "naive": run_tinyserve, "hf": run_hf, "vllm": run_vllm}[args.engine]
    rows = fn(args, args.batch_sizes, prompts_for)
    name = args.engine + ("-triton" if args.triton else "") + (f"-{args.tag}" if args.tag else "")
    save_result(f"throughput-{name}", {"engine": name, "model": args.model, "input_len": args.input_len,
                                       "output_len": args.output_len, "dtype": args.dtype, "rows": rows})


if __name__ == "__main__":
    main()
