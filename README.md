# tinyserve

A small LLM inference engine written from scratch in Python, PyTorch and Triton: a
Llama/Qwen2 forward pass, a paged KV cache, continuous batching with chunked prefill and
preemption, Triton kernels, speculative decoding and an OpenAI-compatible server.
It targets Qwen2.5-0.5B/1.5B and Llama-3.2-1B on a single free T4 (16 GB, fp16).

```
                 HTTP (OpenAI API, SSE)
                          │
                 ┌────────▼────────┐
                 │  FastAPI server │  tinyserve/server/api.py
                 └────────┬────────┘
                          │ asyncio <-> engine thread
                 ┌────────▼────────┐
                 │   AsyncEngine   │  tinyserve/engine/async_engine.py
                 └────────┬────────┘
                 ┌────────▼────────┐  every step: schedule -> run -> sample
                 │    LLMEngine    │  tinyserve/engine/llm_engine.py
                 └──┬──────────┬───┘
       ┌────────────▼──┐    ┌──▼──────────────┐
       │   Scheduler   │    │   ModelRunner   │  flat token batch + attention metadata
       │ token budget, │    │  KV cache tensors│
       │ chunked       │    │  swap / CoW ops │
       │ prefill,      │    └──┬──────────────┘
       │ preemption    │       │
       └──────┬────────┘    ┌──▼──────────────┐
       ┌──────▼────────┐    │  TransformerLM  │  RMSNorm, RoPE, GQA, SwiGLU (model/)
       │ BlockManager  │    │ paged attention │  attention.py / kernels/ (Triton)
       │ ref counts,   │    └─────────────────┘
       │ copy-on-write │
       └───────────────┘
```

## What is in it

| Part | Where | Notes |
|---|---|---|
| Model from scratch | `tinyserve/model/` | RMSNorm, neox RoPE (plus Llama-3 frequency scaling), grouped-query attention, SwiGLU. q/k/v and gate/up are merged into one GEMM each. Loads Hugging Face safetensors directly. |
| Paged KV cache | `tinyserve/kv/block_manager.py`, `tinyserve/attention.py` | Fixed-size blocks, a block table per sequence, a ref-counted allocator, copy-on-write so parallel samples (`n > 1`) share the prompt's blocks, CPU swap space. |
| Naive baseline | `EngineConfig.naive()` | One contiguous `max_model_len` slab per sequence and request-level (static) batching. It is the same engine with block size = `max_model_len`, so the comparison isolates allocation granularity and scheduling. |
| Scheduler | `tinyserve/engine/scheduler.py` | Iteration-level batching under a token budget, chunked prefill, FCFS admission with a free-block watermark, preemption of the newest request by swapping or recomputing. |
| Triton kernels | `tinyserve/kernels/` | Paged-attention decode (one program per sequence and KV head, online softmax, GQA group shares each K/V load), fused residual-add + RMSNorm, fused RoPE for q and k. |
| Speculative decoding | `tinyserve/spec/speculative.py` | Draft proposes k tokens, target verifies in one pass, greedy match or rejection sampling, both paged caches rolled back to the accepted prefix. |
| Serving | `tinyserve/server/api.py` | `/v1/completions`, `/v1/chat/completions`, SSE streaming, stop strings, abort on disconnect, `/metrics`. |
| Benchmarks | `bench/`, `scripts/` | Throughput vs batch size (tinyserve, HF `generate`, vLLM), kernel microbenchmarks, KV waste, speculative decoding, an HTTP load generator, plots. |

## Testing

```bash
pip install -e ".[dev]"
pytest -q                                       # 48 tests on CPU; kernel tests skip without a GPU
TRITON_INTERPRET=1 pytest -q tests/test_kernels.py   # 35 kernel tests on CPU via Triton's interpreter
```

| Test file | What it checks |
|---|---|
| `test_model_parity.py` | Logits and 40-token greedy outputs equal Hugging Face `transformers` exactly (fp32) for random Qwen2 (tied and untied embeddings), Llama, Llama with Llama-3 RoPE scaling, and plain MHA, with and without chunked prefill. |
| `test_block_manager.py` | Allocation, ref counts, copy-on-write, swap round trip, trimming. |
| `test_scheduler.py` | With a KV cache far too small for the load, outputs under both preemption modes equal the unconstrained run; no leaked blocks after every step; no starvation; chunked prefill stays within the budget; static batching waits for the whole batch; parallel samples share prompt blocks. |
| `test_kernels.py` | Each Triton kernel against its PyTorch reference in fp16 and fp32 across Qwen2.5-0.5B/1.5B head shapes, block sizes and ragged contexts; the whole engine with Triton on gives the same tokens. |
| `test_speculative.py` | Greedy speculative output equals target-only output for k = 1, 3, 5; self-drafting accepts everything; rejection sampling reproduces the target distribution (40k-sample test). |
| `test_api.py` | Completions, chat, streaming equals non-streaming, concurrent requests, bad requests, metrics. |

Real-weight parity on 120 prompts (`scripts/parity_hf.py`) and all GPU benchmarks run from
[`notebooks/colab_t4.ipynb`](notebooks/colab_t4.ipynb) (Google Colab, free T4) or
[`notebooks/kaggle_t4.ipynb`](notebooks/kaggle_t4.ipynb) (Kaggle, free T4).

### What has been verified so far, and where

Latest full run (2026-12-12, CPU, PyTorch 2.15, Triton 3.9): **83 / 83 tests pass**
(48 engine, scheduler, parity, speculative and API tests, plus 35 Triton kernel tests under
`TRITON_INTERPRET=1`).

* **On CPU (development machine, no GPU):** every test above, including the Triton kernels through
  `TRITON_INTERPRET=1` and the end-to-end server + load generator with a small random model.
  Parity was checked against `transformers` on small random checkpoints, because the
  development machine could not download real weights.
* **Not yet run:** real Qwen2.5 weights, the kernels compiled for a real GPU, and every
  performance number. These run in the T4 notebook; the results below stay empty until then.

## Quick start

```python
from tinyserve import EngineConfig, LLMEngine, SamplingParams

engine = LLMEngine.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct",
                                   EngineConfig(max_num_seqs=64, use_triton=True),
                                   device="cuda")
out = engine.generate(["The capital of India is"], SamplingParams(max_tokens=32))
print(engine.tokenizer.decode(out[0].outputs[0]))
```

```bash
python -m tinyserve.server.api --model Qwen/Qwen2.5-1.5B-Instruct --triton --port 8000
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Hi!"}],"max_tokens":64,"stream":true}'
python -m bench.loadgen --url http://localhost:8000 --rate 4 --num-requests 200
```

## Results (T4, fp16)

> To be filled from `notebooks/colab_t4.ipynb` (`python scripts/summarize.py` prints these tables).
> Nothing here is estimated.

**Throughput, Qwen2.5-1.5B, 256 prompt / 128 output tokens (output tokens/s)**

| engine | bs=1 | bs=4 | bs=16 | bs=32 | bs=64 |
|---|---|---|---|---|---|
| HF `generate` | _TBD_ | _TBD_ | _TBD_ | _TBD_ | — |
| tinyserve naive (static batching) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| tinyserve paged | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| tinyserve paged + Triton | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| vLLM | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

**Latency under load (server, Poisson arrivals):** TTFT p50/p99 _TBD_, TPOT p50/p99 _TBD_.

**KV memory waste** (1000-request trace, prompts 32–1024, outputs 16–512, `max_model_len` 2048;
hardware-independent, measured: `python -m bench.kv_waste`, raw output in `results/kv_waste-n1.json`
and `results/kv_waste-n4.json`):

| Cache | Wasted slots | Slots reserved | vs naive |
|---|---:|---:|---:|
| naive (contiguous `max_model_len` slab per sequence) | 61.65% | 2,048,000 | 1.0× |
| paged, block 8 | 0.44% | 788,856 | 2.60× less memory |
| **paged, block 16** | **0.94%** | **792,848** | **2.58× less memory** |
| paged, block 32 | 1.83% | 800,000 | 2.56× less memory |
| naive, 4 parallel samples per request | 61.65% | 8,192,000 | 1.0× |
| paged block 16, 4 samples sharing prompt blocks (copy-on-write) | 3.24% | 1,624,688 | **5.04× less memory** |

**Speculative decoding** (0.5B draft, 1.5B target, greedy): acceptance _TBD_, speedup _TBD_ at k = _TBD_.

**Parity with HF on real weights** (120 prompts × 64 greedy tokens, fp16): _TBD_ / 120 identical.

Plots: `docs/plots/` after running `python -m bench.plot`.

## Design notes

See [`docs/design.md`](docs/design.md): why decode is memory-bound, KV-cache sizing and what
GQA saves, what paging removes, continuous vs static batching, why speculative decoding is
lossless, and swap vs recompute.

## Known limitations

* No CUDA graphs, so small-batch decode pays Python and kernel-launch overhead that vLLM avoids.
* Prefill attention uses PyTorch SDPA per sequence; only the decode attention has a Triton kernel.
* Speculative decoding runs on a fixed batch (its own loop), not inside the continuous-batching scheduler.
* Not done (stretch goals): radix-tree prefix caching, int8 weight-only quantization.

## References

Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention* (2023) ·
Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (2022) ·
Leviathan et al., *Fast Inference from Transformers via Speculative Decoding* (2023) ·
Dao et al., *FlashAttention* (2022, 2023) · the Triton tutorials.
