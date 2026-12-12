# Design notes

Short answers to the questions this engine is built around, with the numbers worked out
for the two target models. All figures here are arithmetic from the model configs and the
T4 datasheet, not measurements.

| | Qwen2.5-0.5B | Qwen2.5-1.5B |
|---|---|---|
| layers | 24 | 28 |
| query heads / KV heads | 14 / 2 | 12 / 2 |
| head dim | 64 | 128 |
| weights (fp16) | ~1.0 GB | ~3.1 GB |

## Why is decode memory-bandwidth-bound and prefill compute-bound?

A forward pass over T tokens does about `2 x params x T` FLOPs but reads every weight
once, whatever T is. Arithmetic intensity is therefore roughly T FLOPs per byte of weights.

* **Prefill** processes the whole prompt at once (T in the hundreds or thousands), so the
  GPU does many FLOPs per byte loaded: compute-bound.
* **Decode** processes one new token per sequence (T = batch size). For small batches each
  weight byte loaded feeds only a few FLOPs: memory-bound. A T4 has ~65 TFLOP/s of fp16
  tensor throughput and ~320 GB/s of bandwidth, a ratio of ~200 FLOPs/byte, so decode
  stays memory-bound until the batch is in the hundreds. At batch 1 the ceiling for the
  1.5B model is about 320 GB/s / 3.1 GB ≈ 100 tokens/s, and the only way up is to share
  each weight read across more sequences: batching.

The KV cache adds to this: each decode step also reads every cached K/V of every sequence.

## How big is the KV cache, and what does GQA save?

`bytes = 2 (K and V) x layers x kv_heads x head_dim x seq_len x bytes_per_value`

* Qwen2.5-1.5B, fp16: 2 × 28 × 2 × 128 × 2 = **28 KiB per token**; a 4096-token sequence
  holds 112 MiB.
* Qwen2.5-0.5B, fp16: 2 × 24 × 2 × 64 × 2 = **12 KiB per token**.

With full multi-head attention the KV head count would equal the query head count (12 and
14), so grouped-query attention cuts the cache **6×** for the 1.5B model and **7×** for the
0.5B model. That is directly more concurrent sequences in the same memory, and less KV to
read per decode step. The decode kernel exploits the grouping: one program serves all
query heads of a KV head, so each K/V block is read once per group.

## What fragmentation does paging remove?

A contiguous cache must reserve `max_model_len` slots per sequence up front, since the
output length is unknown. Most of that reservation is never used (internal
fragmentation), and differently sized reservations leave holes between them (external
fragmentation). Paging allocates fixed-size blocks on demand from a free list:

* External fragmentation disappears: any free block can serve any sequence.
* Internal fragmentation is at most `block_size - 1` slots per sequence (the tail of its
  last block), instead of `max_model_len - length`.
* Blocks can be shared. Parallel samples of one prompt point at the same prompt blocks
  (ref count > 1) and copy a block only when they first write into it (copy-on-write).

`bench/kv_waste.py` measures this on a request trace through the real block manager.

## Why does continuous batching beat static batching, and what does it cost?

Static batching runs a batch until its *longest* request finishes. Short requests that
finish early leave their slot idle, and new requests wait for the whole batch. Continuous
(iteration-level) batching, from Orca, re-forms the batch every step: finished sequences
leave and waiting ones join immediately, so the GPU always works on a full batch.
Throughput rises, and a short request no longer waits behind a long one.

The cost is that decode steps share the GPU with newly admitted prefills, so the time per
output token of running requests jitters upward when a big prompt arrives. Chunked
prefill bounds that: a prompt is split into chunks that fit the per-step token budget, so
no single step stalls the running decodes for a whole long prompt. The budget trades
time-to-first-token (bigger chunks) against inter-token latency (smaller chunks).

## Why is speculative decoding lossless, and what sets its speedup?

The draft proposes x with probability q(x). The target accepts it with probability
min(1, p(x)/q(x)); if rejected, a replacement is drawn from the normalised residual
max(0, p − q). Adding the two cases, the emitted token has probability exactly p(x), so
the output distribution is the target's (for greedy decoding: a proposal is kept only if
it equals the target's argmax, so the text is identical). `tests/test_speculative.py`
checks both.

Speedup depends on the acceptance rate α (how often the draft agrees with the target), on
k, and on the cost ratio c = draft step time / target step time. Expected tokens per round
is (1 − α^(k+1)) / (1 − α), and a round costs k draft steps plus one target pass over k+1
tokens; since decode is memory-bound, that target pass costs about the same as a
single-token step. Speedup is high when α is high and c is small, and it shrinks with
batch size, because a large batch already makes the target step more compute-bound.

## Swap or recompute a preempted request?

When the cache runs out, the newest running request is preempted.

* **Swap** copies its KV blocks to CPU memory over PCIe and back later. Cost scales with
  the KV bytes (28 KiB per token for the 1.5B model) and PCIe bandwidth.
* **Recompute** drops its blocks and re-runs prefill over prompt + generated tokens later.
  Cost scales with FLOPs, and prefill is efficient (compute-bound, batched).

Recompute usually wins for short sequences and small models, because one prefill pass is
cheaper than two PCIe transfers, and it needs no CPU memory. Swap wins for long sequences
where re-prefilling would be expensive, and when CPU memory is plentiful. Both are
implemented (`preemption_mode`), and both produce identical outputs in the tests.
