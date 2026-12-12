"""Speculative decoding: a small draft model proposes k tokens, the target verifies them in
one forward pass (Leviathan et al., 2023).

Lossless because of how proposals are accepted:
  * greedy: a proposal is kept only if it equals the target's argmax at that position,
    so the output is exactly the target's greedy output;
  * sampling: proposal x ~ q is kept with probability min(1, p(x)/q(x)); on rejection the
    replacement is drawn from norm(max(0, p - q)). The kept token is then distributed
    exactly as p (see `rejection_sample` and tests/test_speculative.py).
When all k proposals are kept, the target's distribution at the last position gives one
extra "bonus" token, so a round yields between 1 and k + 1 tokens for one target pass.

Both models keep their own paged KV caches. Tokens a model has processed but that were
later rejected are rolled back by moving its `computed` pointer back; their cache slots
are simply overwritten later.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from tinyserve.config import EngineConfig, ModelConfig
from tinyserve.engine.model_runner import ModelRunner, SeqInput
from tinyserve.engine.sampling import probs_for
from tinyserve.engine.sequence import SamplingParams
from tinyserve.kv.block_manager import BlockManager
from tinyserve.model.model import TransformerLM


def rejection_sample(draft_tokens: torch.Tensor, q: torch.Tensor, p: torch.Tensor,
                     generator: torch.Generator | None = None) -> tuple[int, int]:
    """One sequence's verification step.

    draft_tokens: [k] proposals, q: [k, V] draft probs, p: [k + 1, V] target probs.
    Returns (number accepted, the token that follows the accepted prefix).
    """
    k = draft_tokens.shape[0]
    idx = torch.arange(k, device=p.device)
    p_x = p[idx, draft_tokens]
    q_x = q[idx, draft_tokens]
    u = torch.rand(k, device=p.device, generator=generator)
    accept = u * q_x <= p_x  # u < p/q without dividing by a possibly zero q
    rejected = (~accept).nonzero()
    if rejected.numel() == 0:
        nxt = torch.multinomial(p[k], 1, generator=generator)
        return k, int(nxt)
    a = int(rejected[0])
    residual = (p[a] - q[a]).clamp_min(0)
    if residual.sum() <= 0:  # p == q exactly: any sample from p is correct
        residual = p[a]
    nxt = torch.multinomial(residual / residual.sum(), 1, generator=generator)
    return a, int(nxt)


@dataclass
class _Seq:
    sid: int
    tokens: list[int]
    prompt_len: int
    params: SamplingParams
    t_computed: int = 0  # tokens whose KV is in the target cache
    d_computed: int = 0  # tokens whose KV is in the draft cache
    done: bool = False

    @property
    def num_out(self) -> int:
        return len(self.tokens) - self.prompt_len


@dataclass
class SpecStats:
    rounds: int = 0
    proposed: int = 0
    accepted: int = 0
    target_forwards: int = 0
    draft_forwards: int = 0
    generated: int = 0
    seconds: float = 0.0
    per_round_accepts: list[int] = field(default_factory=list)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0

    @property
    def tokens_per_target_forward(self) -> float:
        return self.generated / self.target_forwards if self.target_forwards else 0.0

    def as_dict(self) -> dict:
        return {"rounds": self.rounds, "proposed": self.proposed, "accepted": self.accepted,
                "acceptance_rate": self.acceptance_rate, "target_forwards": self.target_forwards,
                "draft_forwards": self.draft_forwards, "generated": self.generated,
                "tokens_per_target_forward": self.tokens_per_target_forward, "seconds": self.seconds,
                "tokens_per_s": self.generated / self.seconds if self.seconds else 0.0}


class SpeculativeDecoder:
    """Batched speculative decoding over a fixed set of prompts. k=0 gives plain decoding
    with the target alone, which is the baseline for the speedup measurement."""

    def __init__(self, target: TransformerLM, target_cfg: ModelConfig,
                 draft: TransformerLM | None, draft_cfg: ModelConfig | None,
                 k: int = 4, block_size: int = 16, num_blocks: int = 2048, max_model_len: int = 4096,
                 device: str | torch.device = "cpu", dtype: torch.dtype = torch.float32,
                 use_triton: bool = False, eos_token_ids: list[int] | None = None, seed: int = 0) -> None:
        if k > 0 and draft is None:
            raise ValueError("k > 0 needs a draft model")
        if draft_cfg is not None and draft_cfg.vocab_size != target_cfg.vocab_size:
            raise ValueError("draft and target must share a vocabulary")
        self.k = k
        self.device = torch.device(device)
        ecfg = EngineConfig(block_size=block_size, num_gpu_blocks=num_blocks, max_model_len=max_model_len,
                            use_triton=use_triton)
        self.target = ModelRunner(target, target_cfg, ecfg, self.device, dtype, num_blocks)
        self.t_bm = BlockManager(num_blocks, block_size)
        self.draft = None
        if k > 0:
            self.draft = ModelRunner(draft, draft_cfg, ecfg, self.device, dtype, num_blocks)
            self.d_bm = BlockManager(num_blocks, block_size)
        self.eos = set(eos_token_ids if eos_token_ids is not None else target_cfg.eos_token_ids)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)

    # ---- helpers ------------------------------------------------------------------------
    def _run(self, runner: ModelRunner, bm: BlockManager, seqs: list[_Seq], attr: str,
             extra: dict[int, list[int]] | None, num_logits) -> list[torch.Tensor | None]:
        """Feed every not-yet-cached token (plus `extra` proposals) of each sequence."""
        inputs = []
        for s in seqs:
            start = getattr(s, attr)
            toks = (s.tokens + (extra[s.sid] if extra else []))[start:]
            bm.append_slots(s.sid, start, len(toks))
            inputs.append(SeqInput(toks, start, bm.table(s.sid), num_logits(s, len(toks))))
        return runner.execute(inputs)

    def _finish_token(self, s: _Seq, tok: int) -> bool:
        s.tokens.append(tok)
        if (not s.params.ignore_eos and tok in self.eos) or s.num_out >= s.params.max_tokens:
            s.done = True
        return s.done

    def generate(self, prompts: list[list[int]], params: SamplingParams) -> tuple[list[list[int]], SpecStats]:
        stats = SpecStats()
        t0 = time.perf_counter()
        seqs = [_Seq(i, list(p), len(p), params) for i, p in enumerate(prompts)]

        # Prefill the target (its last-position logits give the first token) and the draft.
        logits = self._run(self.target, self.t_bm, seqs, "t_computed", None, lambda s, n: 1)
        stats.target_forwards += 1
        rows = torch.cat(logits)
        first = self._sample_rows(rows, [params] * len(seqs))
        for s, tok in zip(seqs, first):
            s.t_computed = len(s.tokens)
            self._finish_token(s, tok)
            stats.generated += 1
        if self.k > 0:
            self._run(self.draft, self.d_bm, seqs, "d_computed", None, lambda s, n: 0)
            stats.draft_forwards += 1
            for s in seqs:
                s.d_computed = s.prompt_len

        while True:
            active = [s for s in seqs if not s.done]
            if not active:
                break
            stats.rounds += 1
            if self.k == 0:
                logits = self._run(self.target, self.t_bm, active, "t_computed", None, lambda s, n: 1)
                stats.target_forwards += 1
                toks = self._sample_rows(torch.cat(logits), [params] * len(active))
                for s, tok in zip(active, toks):
                    s.t_computed = len(s.tokens)
                    self._finish_token(s, tok)
                    stats.generated += 1
                continue
            self._round(active, params, stats)

        stats.seconds = time.perf_counter() - t0
        for s in seqs:
            self.t_bm.free(s.sid)
            if self.k > 0:
                self.d_bm.free(s.sid)
        return [s.tokens[s.prompt_len:] for s in seqs], stats

    def _sample_rows(self, logits: torch.Tensor, params: list[SamplingParams]) -> list[int]:
        if all(p.greedy for p in params):
            return logits.argmax(-1).tolist()
        probs = probs_for(logits, params)
        return torch.multinomial(probs, 1, generator=self.generator).squeeze(1).tolist()

    def _round(self, active: list[_Seq], params: SamplingParams, stats: SpecStats) -> None:
        k = self.k
        proposals: dict[int, list[int]] = {s.sid: [] for s in active}
        q_rows: dict[int, list[torch.Tensor]] = {s.sid: [] for s in active}
        base_len = {s.sid: len(s.tokens) for s in active}

        # 1. Draft proposes k tokens autoregressively.
        for j in range(k):
            logits = self._run(self.draft, self.d_bm, active, "d_computed", proposals, lambda s, n: 1)
            stats.draft_forwards += 1
            rows = torch.cat(logits)
            q = probs_for(rows, [params] * len(active))
            toks = rows.argmax(-1) if params.greedy else torch.multinomial(q, 1, generator=self.generator).squeeze(1)
            for s, row, tok in zip(active, q, toks.tolist()):
                s.d_computed = base_len[s.sid] + j  # everything fed so far is now cached
                proposals[s.sid].append(tok)
                q_rows[s.sid].append(row)
        stats.proposed += k * len(active)

        # 2. Target scores the last accepted token plus all k proposals in one pass.
        logits = self._run(self.target, self.t_bm, active, "t_computed", proposals, lambda s, n: k + 1)
        stats.target_forwards += 1

        # 3. Accept / reject, then roll the caches back to the accepted prefix.
        for s, lg in zip(active, logits):
            props = proposals[s.sid]
            if params.greedy:
                pred = lg.argmax(-1).tolist()  # pred[i] = target's choice after props[:i]
                a = 0
                while a < k and props[a] == pred[a]:
                    a += 1
                nxt = pred[a]
            else:
                p = probs_for(lg, [params] * (k + 1))
                a, nxt = rejection_sample(torch.tensor(props, device=lg.device), torch.stack(q_rows[s.sid]), p,
                                          self.generator)
            stats.accepted += a
            stats.per_round_accepts.append(a)
            n0 = base_len[s.sid]
            emitted = 0
            for tok in props[:a] + [nxt]:
                emitted += 1
                if self._finish_token(s, tok):
                    break
            stats.generated += emitted
            # Valid cache entries: the old tokens plus the accepted proposals that were fed.
            s.t_computed = n0 + min(a, emitted)
            s.d_computed = n0 + min(a, k - 1, emitted)
            self.t_bm.trim(s.sid, s.t_computed + k + 1)
            self.d_bm.trim(s.sid, s.d_computed + k + 1)
