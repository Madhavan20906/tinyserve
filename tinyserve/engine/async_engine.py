"""Runs LLMEngine on a background thread and streams per-request outputs to asyncio code."""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections.abc import AsyncIterator

from tinyserve.engine.llm_engine import LLMEngine
from tinyserve.engine.sequence import RequestOutput, SamplingParams


class AsyncEngine:
    def __init__(self, engine: LLMEngine) -> None:
        self.engine = engine
        self._inbox: queue.Queue = queue.Queue()
        self._streams: dict[str, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="tinyserve-engine", daemon=True)
        self.step_count = 0
        self.last_error: BaseException | None = None

    def start(self) -> None:
        if not self._thread.is_alive():
            self._thread.start()

    def shutdown(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=5)

    # ---- called from the event loop -----------------------------------------------------
    async def generate(self, prompt: str | list[int], params: SamplingParams,
                       request_id: str) -> AsyncIterator[RequestOutput]:
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()
        self._streams[request_id] = (loop, q)
        self._inbox.put(("add", request_id, prompt, params, time.perf_counter()))
        self._wake.set()
        try:
            while True:
                item = await q.get()
                if isinstance(item, BaseException):
                    raise item
                yield item
                if item.finished:
                    return
        finally:
            self._streams.pop(request_id, None)
            self._inbox.put(("abort", request_id))  # no-op if it already finished
            self._wake.set()

    # ---- engine thread --------------------------------------------------------------------
    def _deliver(self, request_id: str, item) -> None:
        target = self._streams.get(request_id)
        if target is not None:
            loop, q = target
            loop.call_soon_threadsafe(q.put_nowait, item)

    def _drain_inbox(self) -> None:
        while True:
            try:
                msg = self._inbox.get_nowait()
            except queue.Empty:
                return
            if msg[0] == "add":
                _, rid, prompt, params, t = msg
                try:
                    self.engine.add_request(prompt, params, request_id=rid, arrival_time=t)
                except Exception as e:  # bad request: report to that caller only
                    self._deliver(rid, e)
            else:
                self.engine.abort(msg[1])

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._drain_inbox()
            if not self.engine.has_unfinished():
                self._wake.wait(timeout=0.05)
                self._wake.clear()
                continue
            try:
                outputs = self.engine.step()
            except BaseException as e:  # keep serving; fail the in-flight requests
                self.last_error = e
                for rid in list(self.engine.requests):
                    self._deliver(rid, RuntimeError(f"engine step failed: {e!r}"))
                    self.engine.abort(rid)
                continue
            self.step_count += 1
            for out in outputs:
                self._deliver(out.request_id, out)
                if out.finished:
                    self.engine.requests.pop(out.request_id, None)
