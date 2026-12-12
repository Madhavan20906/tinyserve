"""OpenAI-compatible HTTP server (completions and chat completions, with SSE streaming).

    python -m tinyserve.server.api --model Qwen/Qwen2.5-1.5B-Instruct --port 8000
"""

from __future__ import annotations

import argparse
import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from tinyserve.engine.async_engine import AsyncEngine
from tinyserve.engine.llm_engine import LLMEngine
from tinyserve.engine.sequence import SamplingParams
from tinyserve.tokenizer import incremental_text


class _Common(BaseModel):
    model: str | None = None
    max_tokens: int = 128
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    stream: bool = False
    stop: str | list[str] | None = None
    ignore_eos: bool = False  # extension used by the load generator
    n: int = Field(1, ge=1, le=1)


class CompletionRequest(_Common):
    prompt: str | list[int]


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(_Common):
    messages: list[ChatMessage]


def _params(req: _Common) -> SamplingParams:
    return SamplingParams(max_tokens=req.max_tokens, temperature=req.temperature, top_p=req.top_p,
                          top_k=req.top_k, ignore_eos=req.ignore_eos)


def _stops(stop: str | list[str] | None) -> list[str]:
    if stop is None:
        return []
    return [stop] if isinstance(stop, str) else list(stop)


def _apply_stop(text: str, stops: list[str]) -> tuple[str, bool]:
    for s in stops:
        i = text.find(s)
        if i != -1:
            return text[:i], True
    return text, False


def _sse(obj: Any) -> str:
    return f"data: {json.dumps(obj)}\n\n"


def create_app(engine: LLMEngine, model_name: str = "tinyserve") -> FastAPI:
    aengine = AsyncEngine(engine)
    tok = engine.tokenizer

    @asynccontextmanager
    async def lifespan(_app):
        aengine.start()
        yield
        aengine.shutdown()

    app = FastAPI(title="tinyserve", lifespan=lifespan)
    app.state.engine = aengine

    async def run(prompt, params, stops, rid, http_req: Request, chat: bool):
        """Yield (delta_text, finish_reason, output) as tokens arrive."""
        text = ""
        sent = ""
        async for out in aengine.generate(prompt, params, rid):
            ids = out.outputs[0]
            text, _ = incremental_text(tok, ids, text)
            visible, hit_stop = _apply_stop(text, stops)
            # Hold back a tail that could be the beginning of a stop string.
            hold = max((len(s) - 1 for s in stops), default=0)
            safe = visible if (hit_stop or out.finished) else visible[:max(len(sent), len(visible) - hold)]
            delta, sent = safe[len(sent):], safe
            reason = None
            if hit_stop:
                reason = "stop"
            elif out.finished:
                reason = "stop" if out.finish_reasons[0] == "stop" else "length"
            yield delta, reason, out
            if reason is not None:
                return
            if await http_req.is_disconnected():
                return

    def usage(out) -> dict:
        c = len(out.outputs[0])
        return {"prompt_tokens": out.prompt_len, "completion_tokens": c, "total_tokens": out.prompt_len + c}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "tinyserve"}]}

    @app.get("/metrics")
    async def metrics():
        e = aengine.engine
        bm = e.block_manager
        data = {
            "running": len(e.scheduler.running), "waiting": len(e.scheduler.waiting),
            "swapped": len(e.scheduler.swapped), "free_gpu_blocks": bm.gpu.num_free,
            "total_gpu_blocks": bm.gpu.num_blocks, "num_preemptions": e.scheduler.num_preemptions,
            "steps": aengine.step_count,
        }
        try:
            import torch

            if e.device.type == "cuda":
                data["cuda_memory_allocated"] = torch.cuda.memory_allocated(e.device)
        except Exception:
            pass
        try:
            import resource

            data["max_rss_kb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except Exception:
            pass
        return data

    async def handle(req: _Common, prompt, http_req: Request, chat: bool):
        rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
        created = int(time.time())
        params = _params(req)
        stops = _stops(req.stop)
        obj = "chat.completion" if chat else "text_completion"

        if req.stream:
            async def events():
                if chat:
                    yield _sse({"id": rid, "object": "chat.completion.chunk", "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
                try:
                    async for delta, reason, _ in run(prompt, params, stops, rid, http_req, chat):
                        if not delta and reason is None:
                            continue
                        if chat:
                            choice = {"index": 0, "delta": {"content": delta} if delta else {},
                                      "finish_reason": reason}
                            yield _sse({"id": rid, "object": "chat.completion.chunk", "created": created,
                                        "model": model_name, "choices": [choice]})
                        else:
                            yield _sse({"id": rid, "object": "text_completion", "created": created,
                                        "model": model_name,
                                        "choices": [{"index": 0, "text": delta, "finish_reason": reason}]})
                except Exception as e:
                    yield _sse({"error": {"message": str(e)}})
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")

        text, reason, last = "", None, None
        try:
            async for delta, r, out in run(prompt, params, stops, rid, http_req, chat):
                text += delta
                reason, last = r, out
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        if last is None:
            raise HTTPException(status_code=499, detail="client disconnected")
        if chat:
            choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason}
        else:
            choice = {"index": 0, "text": text, "finish_reason": reason}
        return JSONResponse({"id": rid, "object": obj, "created": created, "model": model_name,
                             "choices": [choice], "usage": usage(last)})

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, http_req: Request):
        return await handle(req, req.prompt, http_req, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest, http_req: Request):
        prompt = tok.apply_chat_template([m.model_dump() for m in req.messages])
        return await handle(req, prompt, http_req, chat=True)

    return app


def main() -> None:
    import torch
    import uvicorn

    from tinyserve.config import EngineConfig

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float16", choices=["float16", "float32", "bfloat16"])
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-num-seqs", type=int, default=64)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--num-cpu-blocks", type=int, default=0)
    ap.add_argument("--preemption-mode", default="recompute", choices=["recompute", "swap"])
    ap.add_argument("--triton", action="store_true", help="use the Triton kernels")
    ap.add_argument("--byte-tokenizer", action="store_true", help="testing: UTF-8 byte tokenizer")
    args = ap.parse_args()

    ecfg = EngineConfig(block_size=args.block_size, max_num_seqs=args.max_num_seqs,
                        max_num_batched_tokens=args.max_num_batched_tokens, max_model_len=args.max_model_len,
                        gpu_memory_utilization=args.gpu_memory_utilization, num_cpu_blocks=args.num_cpu_blocks,
                        preemption_mode=args.preemption_mode, use_triton=args.triton)
    dtype = getattr(torch, args.dtype)
    if args.byte_tokenizer:
        from tinyserve.model.loader import load_model
        from tinyserve.tokenizer import ByteTokenizer

        model, cfg = load_model(args.model, args.device, dtype)
        engine = LLMEngine(model, cfg, ecfg, ByteTokenizer(), args.device, dtype)
    else:
        engine = LLMEngine.from_pretrained(args.model, ecfg, device=args.device, dtype=dtype)
    uvicorn.run(create_app(engine, args.model), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
