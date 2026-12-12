"""Load generator for any OpenAI-compatible server (tinyserve or vLLM).

Sends streaming /v1/completions requests with Poisson arrivals and records TTFT,
time per output token (TPOT), inter-token latency (ITL) and end-to-end latency.

    python -m bench.loadgen --url http://localhost:8000 --rate 4 --num-requests 200
    # sustained run that also samples the server's /metrics (memory) every few seconds
    python -m bench.loadgen --url http://localhost:8000 --rate 2 --duration 1800 --poll-metrics
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time

import httpx

from bench.common import percentile, save_result

WORDS = ("alpha beta gamma delta engine token cache block memory batch kernel latency model "
         "throughput paging schedule decode prefill river mountain city music garden").split()


def make_prompt(rng: random.Random, n_words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(n_words))


async def one_request(client, url, model, prompt, max_tokens, results):
    body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
            "ignore_eos": True, "stream": True}
    t0 = time.perf_counter()
    times = []
    ok = True
    try:
        async with client.stream("POST", f"{url}/v1/completions", json=body, timeout=None) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    ok = False
                    break
                if chunk["choices"][0].get("text"):
                    times.append(time.perf_counter())
    except Exception:
        ok = False
    t1 = time.perf_counter()
    results.append({"ok": ok and bool(times), "start": t0, "end": t1, "chunk_times": times})


async def poll_metrics(client, url, samples, stop: asyncio.Event, every: float):
    while not stop.is_set():
        try:
            m = (await client.get(f"{url}/metrics")).json()
            m["t"] = time.perf_counter()
            samples.append(m)
        except Exception:
            pass
        try:
            await asyncio.wait_for(stop.wait(), timeout=every)
        except asyncio.TimeoutError:
            pass


async def main_async(args):
    rng = random.Random(args.seed)
    results, samples = [], []
    stop = asyncio.Event()
    limits = httpx.Limits(max_connections=args.max_concurrency, max_keepalive_connections=args.max_concurrency)
    async with httpx.AsyncClient(limits=limits, timeout=None) as client:
        poller = asyncio.create_task(poll_metrics(client, args.url, samples, stop, args.metrics_every)) \
            if args.poll_metrics else None
        tasks = []
        t_start = time.perf_counter()
        i = 0
        while True:
            if args.duration and time.perf_counter() - t_start > args.duration:
                break
            if not args.duration and i >= args.num_requests:
                break
            prompt = make_prompt(rng, rng.randint(*args.prompt_words))
            out_len = rng.randint(*args.output_len)
            tasks.append(asyncio.create_task(one_request(client, args.url, args.model, prompt, out_len, results)))
            i += 1
            await asyncio.sleep(rng.expovariate(args.rate) if args.rate > 0 else 0)
        await asyncio.gather(*tasks)
        wall = time.perf_counter() - t_start
        stop.set()
        if poller:
            await poller

    good = [r for r in results if r["ok"]]
    ttft = [r["chunk_times"][0] - r["start"] for r in good]
    e2e = [r["end"] - r["start"] for r in good]
    tpot = [(r["chunk_times"][-1] - r["chunk_times"][0]) / (len(r["chunk_times"]) - 1)
            for r in good if len(r["chunk_times"]) > 1]
    itl = [b - a for r in good for a, b in zip(r["chunk_times"], r["chunk_times"][1:])]
    n_chunks = sum(len(r["chunk_times"]) for r in good)
    summary = {
        "requests": len(results), "succeeded": len(good), "wall_s": wall,
        "request_rate": args.rate, "output_chunks_per_s": n_chunks / wall,
        **{f"ttft_p{p}": percentile(ttft, p) for p in (50, 90, 99)},
        **{f"tpot_p{p}": percentile(tpot, p) for p in (50, 90, 99)},
        **{f"itl_p{p}": percentile(itl, p) for p in (50, 99)},
        **{f"e2e_p{p}": percentile(e2e, p) for p in (50, 99)},
    }
    print(json.dumps(summary, indent=2))
    save_result(f"loadgen-{args.tag or 'run'}-rate{args.rate}", {"args": vars(args), "summary": summary,
                                                                "metrics_samples": samples})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--rate", type=float, default=4.0, help="requests per second (Poisson); 0 = all at once")
    ap.add_argument("--num-requests", type=int, default=200)
    ap.add_argument("--duration", type=float, default=0, help="seconds; overrides --num-requests")
    ap.add_argument("--prompt-words", type=int, nargs=2, default=[20, 400])
    ap.add_argument("--output-len", type=int, nargs=2, default=[16, 256])
    ap.add_argument("--max-concurrency", type=int, default=512)
    ap.add_argument("--poll-metrics", action="store_true")
    ap.add_argument("--metrics-every", type=float, default=5.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
