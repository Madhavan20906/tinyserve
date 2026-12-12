"""Token-exact parity with Hugging Face transformers on real weights.

    python scripts/parity_hf.py --model Qwen/Qwen2.5-0.5B-Instruct --num-prompts 120 --max-tokens 64

For each prompt, both implementations decode greedily (batch size 1 on the HF side, so
padding cannot change its numerics). A prompt passes if the token sequences are equal.
In fp16 two correct implementations can still part ways where the top two logits are
practically tied, because they sum in a different order; so for every mismatch the
script prints the HF logit gap between the top two tokens at the first differing
position. A real bug shows up as a large gap or an early, frequent divergence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.prompts import parity_prompts  # noqa: E402
from tinyserve import EngineConfig, LLMEngine, SamplingParams  # noqa: E402
from tinyserve.model.loader import load_model, resolve_model_path  # noqa: E402
from tinyserve.tokenizer import HFTokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--num-prompts", type=int, default=120)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--triton", action="store_true")
    ap.add_argument("--chat", action="store_true", help="wrap prompts in the chat template")
    ap.add_argument("--out", default="results/parity.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, args.dtype)
    path = resolve_model_path(args.model)
    tok = HFTokenizer(path)
    texts = parity_prompts(args.num_prompts)
    prompts = [tok.apply_chat_template([{"role": "user", "content": t}]) if args.chat else tok.encode(t)
               for t in texts]

    model, cfg = load_model(path, args.device, dtype)
    engine = LLMEngine(model, cfg, EngineConfig(max_num_seqs=32, max_model_len=1024, use_triton=args.triton,
                                                num_gpu_blocks=2048), tok, args.device, dtype)
    ours = [o.outputs[0] for o in engine.generate(prompts, SamplingParams(max_tokens=args.max_tokens,
                                                                          ignore_eos=True))]
    del engine, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    hf = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(args.device).eval()
    report = []
    for p, mine in zip(prompts, ours):
        ids = torch.tensor([p], device=args.device)
        with torch.no_grad():
            out = hf.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_tokens,
                              min_new_tokens=args.max_tokens, do_sample=False, pad_token_id=tok.eos_token_ids[0],
                              output_scores=True, return_dict_in_generate=True)
        ref = out.sequences[0, len(p):].tolist()
        entry = {"prompt_len": len(p), "match": ref == mine}
        if ref != mine:
            i = next(j for j, (a, b) in enumerate(zip(ref, mine)) if a != b)
            top2 = out.scores[i][0].float().topk(2).values
            entry.update({"first_diff": i, "hf_top2_gap": float(top2[0] - top2[1])})
        report.append(entry)
    n_match = sum(r["match"] for r in report)
    gaps = [r["hf_top2_gap"] for r in report if not r["match"]]
    summary = {"model": args.model, "dtype": args.dtype, "triton": args.triton, "prompts": len(report),
               "max_tokens": args.max_tokens, "exact_matches": n_match,
               "mismatch_first_diff": [r["first_diff"] for r in report if not r["match"]],
               "mismatch_top2_gaps": gaps}
    print(json.dumps(summary, indent=2))
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"summary": summary, "per_prompt": report}, f, indent=2)


if __name__ == "__main__":
    main()
