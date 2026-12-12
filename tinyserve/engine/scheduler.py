"""Iteration-level (continuous) batching with chunked prefill and preemption.

Every engine step the scheduler builds a batch under a token budget:

1. Running sequences first, oldest first. A decode needs 1 token; a sequence still in
   prefill gets as many prompt tokens as the budget allows (chunked prefill). If the
   KV cache cannot hold the new tokens, the *newest* running sequence is preempted
   (swapped to CPU or dropped and recomputed later) until it can.
2. If nothing was preempted, swapped-out sequences are brought back.
3. Then waiting requests are admitted, FCFS, while budget, sequence slots and free
   blocks (minus a small watermark) allow.

With policy="static" the scheduler behaves like classic request-level batching: a new
batch is admitted only when the previous batch has fully finished.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from tinyserve.config import EngineConfig
from tinyserve.engine.sequence import Sequence, SeqStatus
from tinyserve.kv.block_manager import BlockManager


@dataclass
class SchedulerOutput:
    scheduled: list[tuple[Sequence, int]] = field(default_factory=list)  # (seq, num new tokens)
    swap_in: list[tuple[int, int]] = field(default_factory=list)  # (cpu block, gpu block)
    swap_out: list[tuple[int, int]] = field(default_factory=list)  # (gpu block, cpu block)
    copies: list[tuple[int, int]] = field(default_factory=list)  # copy-on-write (src, dst)
    preempted: list[Sequence] = field(default_factory=list)

    @property
    def num_tokens(self) -> int:
        return sum(n for _, n in self.scheduled)

    @property
    def empty(self) -> bool:
        return not self.scheduled


def _insert_by_arrival(q: deque, seq: Sequence) -> None:
    for i, other in enumerate(q):
        if (seq.arrival_time, seq.id) < (other.arrival_time, other.id):
            q.insert(i, seq)
            return
    q.append(seq)


class Scheduler:
    def __init__(self, cfg: EngineConfig, block_manager: BlockManager) -> None:
        self.cfg = cfg
        self.bm = block_manager
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.swapped: deque[Sequence] = deque()
        self.num_preemptions = 0

    # ---- queue management ------------------------------------------------------------
    def add(self, seq: Sequence) -> None:
        seq.status = SeqStatus.WAITING
        self.waiting.append(seq)

    def add_running(self, seq: Sequence, after: Sequence) -> None:
        """Place a freshly forked sequence right after its parent."""
        seq.status = SeqStatus.RUNNING
        self.running.insert(self.running.index(after) + 1, seq)

    def finish(self, seq: Sequence, reason: str) -> None:
        seq.status = SeqStatus.FINISHED
        seq.finish_reason = reason
        self.bm.free(seq.id)
        if seq in self.running:
            self.running.remove(seq)

    def abort(self, seq: Sequence) -> None:
        for q in (self.waiting, self.swapped):
            if seq in q:
                q.remove(seq)
        self.finish(seq, "abort")

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running or self.swapped)

    # ---- preemption -------------------------------------------------------------------
    def _preempt(self, seq: Sequence, out: SchedulerOutput) -> None:
        self.num_preemptions += 1
        seq.num_preemptions += 1
        out.preempted.append(seq)
        if self.cfg.preemption_mode == "swap" and self.bm.can_swap_out(seq.id):
            out.swap_out.extend(self.bm.swap_out(seq.id))
            seq.status = SeqStatus.SWAPPED
            _insert_by_arrival(self.swapped, seq)
        else:
            # Recompute: drop the KV cache; prompt + generated tokens are prefilled again later.
            self.bm.free(seq.id)
            seq.num_computed_tokens = 0
            seq.status = SeqStatus.WAITING
            _insert_by_arrival(self.waiting, seq)

    # ---- the scheduling step ------------------------------------------------------------
    def schedule(self) -> SchedulerOutput:
        cfg = self.cfg
        out = SchedulerOutput()
        budget = cfg.max_num_batched_tokens
        chunked = cfg.enable_chunked_prefill

        # 1. running sequences
        queue = deque(self.running)
        kept: list[Sequence] = []
        while queue:
            seq = queue.popleft()
            n = seq.num_uncomputed
            if not chunked and n > budget:
                kept.append(seq)  # whole prompt does not fit this step; try next step
                continue
            n = min(n, budget)
            if n == 0:
                kept.append(seq)
                continue
            while not self.bm.can_append(seq.id, seq.num_computed_tokens, n):
                if queue:
                    self._preempt(queue.pop(), out)
                else:
                    self._preempt(seq, out)
                    seq = None
                    break
            if seq is None:
                break
            out.copies.extend(self.bm.append_slots(seq.id, seq.num_computed_tokens, n))
            out.scheduled.append((seq, n))
            budget -= n
            kept.append(seq)
        self.running = kept

        if out.preempted:
            return out

        # 2. swapped sequences
        while self.swapped and len(self.running) < cfg.max_num_seqs:
            seq = self.swapped[0]
            n = min(seq.num_uncomputed, budget)
            if n <= 0 or not self.bm.can_swap_in(seq.id, seq.num_computed_tokens, n):
                break
            self.swapped.popleft()
            out.swap_in.extend(self.bm.swap_in(seq.id))
            out.copies.extend(self.bm.append_slots(seq.id, seq.num_computed_tokens, n))
            seq.status = SeqStatus.RUNNING
            self.running.append(seq)
            out.scheduled.append((seq, n))
            budget -= n

        if self.swapped:
            return out
        if cfg.scheduling_policy == "static" and self.running:
            return out

        # 3. waiting sequences
        while self.waiting and len(self.running) < cfg.max_num_seqs and budget > 0:
            seq = self.waiting[0]
            n = seq.num_uncomputed
            if n > budget:
                if not chunked:
                    break
                n = budget
            if not self.bm.can_append(seq.id, seq.num_computed_tokens, n, use_watermark=True):
                break
            self.waiting.popleft()
            out.copies.extend(self.bm.append_slots(seq.id, seq.num_computed_tokens, n))
            seq.status = SeqStatus.RUNNING
            self.running.append(seq)
            out.scheduled.append((seq, n))
            budget -= n
        return out
