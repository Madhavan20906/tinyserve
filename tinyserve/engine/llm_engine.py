"""The offline engine: add requests, call step() until done."""

from __future__ import annotations

import itertools
import time

import torch

from tinyserve.config import EngineConfig, ModelConfig
from tinyserve.engine.model_runner import ModelRunner, SeqInput, profile_num_blocks
from tinyserve.engine.sampling import sample
from tinyserve.engine.scheduler import Scheduler, SchedulerOutput
from tinyserve.engine.sequence import Request, RequestOutput, SamplingParams, Sequence
from tinyserve.kv.block_manager import BlockManager
from tinyserve.model.model import TransformerLM
from tinyserve.tokenizer import Tokenizer


class LLMEngine:
    def __init__(self, model: TransformerLM, model_cfg: ModelConfig, engine_cfg: EngineConfig,
                 tokenizer: Tokenizer | None = None, device: str | torch.device = "cpu",
                 dtype: torch.dtype = torch.float32, seed: int = 0) -> None:
        self.model = model
        self.model_cfg = model_cfg
        self.cfg = engine_cfg
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.dtype = dtype
        num_blocks = profile_num_blocks(model, model_cfg, engine_cfg, self.device, dtype)
        if num_blocks * engine_cfg.block_size < engine_cfg.max_model_len:
            raise ValueError("KV cache is too small to hold even one max_model_len sequence")
        self.runner = ModelRunner(model, model_cfg, engine_cfg, self.device, dtype, num_blocks)
        self.block_manager = BlockManager(num_blocks, engine_cfg.block_size, engine_cfg.num_cpu_blocks,
                                          engine_cfg.watermark)
        self.scheduler = Scheduler(engine_cfg, self.block_manager)
        self.requests: dict[str, Request] = {}
        self._ids = itertools.count()
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        eos = list(model_cfg.eos_token_ids)
        if tokenizer is not None:
            eos += [e for e in tokenizer.eos_token_ids if e not in eos]
        self.eos_token_ids = set(eos)
        self.stats = {"steps": 0, "prefill_tokens": 0, "decode_tokens": 0, "max_running": 0}

    @classmethod
    def from_pretrained(cls, name_or_path: str, engine_cfg: EngineConfig | None = None,
                        device: str = "cuda", dtype: torch.dtype = torch.float16, **kw) -> "LLMEngine":
        from tinyserve.model.loader import load_model, resolve_model_path
        from tinyserve.tokenizer import HFTokenizer

        path = resolve_model_path(name_or_path)
        model, cfg = load_model(path, device, dtype)
        return cls(model, cfg, engine_cfg or EngineConfig(), HFTokenizer(path), device, dtype, **kw)

    # ---- requests ---------------------------------------------------------------------
    def add_request(self, prompt: str | list[int], params: SamplingParams | None = None,
                    request_id: str | None = None, arrival_time: float | None = None) -> str:
        params = params or SamplingParams()
        if isinstance(prompt, str):
            if self.tokenizer is None:
                raise ValueError("a tokenizer is needed for text prompts")
            ids, text = self.tokenizer.encode(prompt), prompt
        else:
            ids, text = list(prompt), None
        if not ids:
            raise ValueError("empty prompt")
        if len(ids) + params.max_tokens > self.cfg.max_model_len:
            raise ValueError(f"prompt ({len(ids)}) + max_tokens ({params.max_tokens}) exceeds "
                             f"max_model_len ({self.cfg.max_model_len})")
        rid = request_id or f"req-{next(self._ids)}"
        req = Request(rid, ids, params, arrival_time, text)
        self.requests[rid] = req
        self.scheduler.add(req.seqs[0])
        return rid

    def abort(self, request_id: str) -> None:
        req = self.requests.pop(request_id, None)
        if req is None:
            return
        for s in req.seqs:
            if not s.finished:
                self.scheduler.abort(s)

    def has_unfinished(self) -> bool:
        return self.scheduler.has_unfinished()

    # ---- one iteration ----------------------------------------------------------------
    def step(self) -> list[RequestOutput]:
        sched = self.scheduler.schedule()
        self.stats["steps"] += 1
        self.stats["max_running"] = max(self.stats["max_running"], len(self.scheduler.running))
        if sched.empty:
            return []
        self._run_cache_ops(sched)
        inputs, needs_sample = [], []
        for seq, n in sched.scheduled:
            start = seq.num_computed_tokens
            done_prefill = start + n == seq.num_tokens
            inputs.append(SeqInput(seq.tokens_slice(start, start + n), start,
                                   self.block_manager.table(seq.id), 1 if done_prefill else 0))
            needs_sample.append(done_prefill)
            if n > 1 or len(seq.output_token_ids) == 0:
                self.stats["prefill_tokens"] += n
            else:
                self.stats["decode_tokens"] += n
        logits_list = self.runner.execute(inputs)
        for seq, n in sched.scheduled:
            seq.num_computed_tokens += n

        # Collect rows to sample, expanding parents of n>1 requests into their forks.
        rows, row_seqs, touched = [], [], {}
        for (seq, _), logits, ns in zip(sched.scheduled, logits_list, needs_sample):
            if not ns:
                continue
            req = seq.request
            targets = [seq]
            if not req.forked:
                for _ in range(req.params.n - 1):
                    child = seq.fork()
                    self.block_manager.fork(seq.id, child.id)
                    self.scheduler.add_running(child, after=seq)
                    req.seqs.append(child)
                    targets.append(child)
                req.forked = True
            for t in targets:
                rows.append(logits[0])
                row_seqs.append(t)
        if rows:
            tokens = sample(torch.stack(rows), [s.request.params for s in row_seqs], self.generator).tolist()
            for seq, tok in zip(row_seqs, tokens):
                seq.append_token(tok)
                touched[seq.request.request_id] = seq.request
                self._check_stop(seq, tok)
        return [self._output(req) for req in touched.values()]

    def _run_cache_ops(self, sched: SchedulerOutput) -> None:
        # Order matters: blocks freed by a swap-out may be reused by CoW copies or new tokens.
        self.runner.swap_out(sched.swap_out)
        self.runner.swap_in(sched.swap_in)
        self.runner.copy_blocks(sched.copies)

    def _check_stop(self, seq: Sequence, tok: int) -> None:
        p = seq.request.params
        reason = None
        if not p.ignore_eos and tok in self.eos_token_ids:
            reason = "stop"
        elif tok in p.stop_token_ids:
            reason = "stop"
        elif len(seq.output_token_ids) >= p.max_tokens:
            reason = "length"
        elif seq.num_tokens >= self.cfg.max_model_len:
            reason = "length"
        if reason:
            self.scheduler.finish(seq, reason)

    def _output(self, req: Request) -> RequestOutput:
        return RequestOutput(
            request_id=req.request_id,
            outputs=[list(s.output_token_ids) for s in req.seqs],
            finished=req.finished,
            finish_reasons=[s.finish_reason for s in req.seqs],
            new_token_counts=[len(s.output_token_ids) for s in req.seqs],
            prompt_len=len(req.prompt_token_ids),
            arrival_time=req.arrival_time,
            first_token_time=req.first_token_time,
            token_times=[list(s.token_times) for s in req.seqs],
        )

    # ---- offline convenience ------------------------------------------------------------
    def generate(self, prompts: list[str | list[int]], params: SamplingParams | list[SamplingParams] | None = None,
                 ) -> list[RequestOutput]:
        if not isinstance(params, list):
            params = [params or SamplingParams()] * len(prompts)
        ids = [self.add_request(p, sp) for p, sp in zip(prompts, params)]
        final: dict[str, RequestOutput] = {}
        while self.has_unfinished():
            for out in self.step():
                if out.finished:
                    final[out.request_id] = out
        for rid in ids:
            self.requests.pop(rid, None)
        return [final[r] for r in ids]

    def benchmark_generate(self, prompts: list[list[int]], params: SamplingParams) -> dict:
        t0 = time.perf_counter()
        outs = self.generate(prompts, params)
        dt = time.perf_counter() - t0
        n_out = sum(len(o.outputs[0]) for o in outs)
        return {"seconds": dt, "output_tokens": n_out, "tokens_per_s": n_out / dt}
