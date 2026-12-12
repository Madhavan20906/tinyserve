"""Requests, sequences and sampling parameters."""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from enum import Enum


@dataclass
class SamplingParams:
    max_tokens: int = 64
    temperature: float = 0.0  # 0 = greedy
    top_p: float = 1.0
    top_k: int = 0  # 0 = disabled
    n: int = 1  # parallel samples sharing the prompt's KV blocks
    stop_token_ids: list[int] = field(default_factory=list)
    ignore_eos: bool = False

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0


class SeqStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    SWAPPED = "swapped"
    FINISHED = "finished"


_seq_ids = itertools.count()


class Sequence:
    def __init__(self, request: "Request", prompt_token_ids: list[int], arrival_time: float) -> None:
        self.id = next(_seq_ids)
        self.request = request
        self.prompt_token_ids = list(prompt_token_ids)
        self.output_token_ids: list[int] = []
        self.num_computed_tokens = 0  # tokens whose K/V are in the cache
        self.status = SeqStatus.WAITING
        self.arrival_time = arrival_time
        self.token_times: list[float] = []
        self.finish_reason: str | None = None
        self.num_preemptions = 0

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def num_uncomputed(self) -> int:
        return self.num_tokens - self.num_computed_tokens

    def token_ids(self) -> list[int]:
        return self.prompt_token_ids + self.output_token_ids

    def tokens_slice(self, start: int, end: int) -> list[int]:
        p = len(self.prompt_token_ids)
        if end <= p:
            return self.prompt_token_ids[start:end]
        if start >= p:
            return self.output_token_ids[start - p:end - p]
        return self.prompt_token_ids[start:] + self.output_token_ids[:end - p]

    def append_token(self, token: int) -> None:
        self.output_token_ids.append(token)
        self.token_times.append(time.perf_counter())

    def fork(self) -> "Sequence":
        child = Sequence(self.request, self.prompt_token_ids, self.arrival_time)
        child.output_token_ids = list(self.output_token_ids)
        child.num_computed_tokens = self.num_computed_tokens
        child.status = self.status
        return child

    @property
    def finished(self) -> bool:
        return self.status == SeqStatus.FINISHED

    def __repr__(self) -> str:
        return (f"Sequence(id={self.id}, status={self.status.value}, tokens={self.num_tokens}, "
                f"computed={self.num_computed_tokens})")


class Request:
    def __init__(self, request_id: str, prompt_token_ids: list[int], params: SamplingParams,
                 arrival_time: float | None = None, prompt: str | None = None) -> None:
        self.request_id = request_id
        self.prompt = prompt
        self.prompt_token_ids = list(prompt_token_ids)
        self.params = params
        self.arrival_time = time.perf_counter() if arrival_time is None else arrival_time
        self.seqs = [Sequence(self, prompt_token_ids, self.arrival_time)]
        self.forked = params.n == 1

    @property
    def finished(self) -> bool:
        return self.forked and all(s.finished for s in self.seqs)

    @property
    def first_token_time(self) -> float | None:
        times = [s.token_times[0] for s in self.seqs if s.token_times]
        return min(times) if times else None


@dataclass
class RequestOutput:
    request_id: str
    # One entry per sample: all output token ids so far.
    outputs: list[list[int]]
    finished: bool
    finish_reasons: list[str | None]
    new_token_counts: list[int]
    prompt_len: int
    arrival_time: float
    first_token_time: float | None
    token_times: list[list[float]]
