import json

import pytest
from fastapi.testclient import TestClient

from tinyserve.server.api import create_app

from conftest import make_engine


@pytest.fixture()
def client(tiny_qwen):
    _, model, cfg, _ = tiny_qwen
    app = create_app(make_engine(model, cfg), "tiny")
    with TestClient(app) as c:
        yield c


def test_models_and_health(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/v1/models").json()["data"][0]["id"] == "tiny"


def test_completion(client):
    r = client.post("/v1/completions", json={"prompt": "hello", "max_tokens": 9, "temperature": 0,
                                             "ignore_eos": True})
    body = r.json()
    assert r.status_code == 200
    assert body["object"] == "text_completion"
    assert body["usage"]["completion_tokens"] == 9
    assert body["choices"][0]["finish_reason"] == "length"


def test_streaming_completion_matches_non_streaming(client):
    req = {"prompt": "stream me", "max_tokens": 12, "temperature": 0, "ignore_eos": True}
    full = client.post("/v1/completions", json=req).json()["choices"][0]["text"]
    chunks, reasons = [], []
    with client.stream("POST", "/v1/completions", json={**req, "stream": True}) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            data = line[len("data: "):]
            if data == "[DONE]":
                break
            c = json.loads(data)["choices"][0]
            chunks.append(c["text"])
            reasons.append(c["finish_reason"])
    assert "".join(chunks) == full
    assert reasons[-1] == "length"


def test_chat_stream(client):
    req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 6, "temperature": 0,
           "ignore_eos": True, "stream": True}
    events = []
    with client.stream("POST", "/v1/chat/completions", json=req) as r:
        for line in r.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                events.append(json.loads(line[6:]))
    assert events[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert events[-1]["choices"][0]["finish_reason"] == "length"


def test_concurrent_requests_and_metrics(client):
    from concurrent.futures import ThreadPoolExecutor

    def one(i):
        return client.post("/v1/completions", json={"prompt": f"p{i}", "max_tokens": 5 + i, "temperature": 0.7,
                                                    "ignore_eos": True}).json()

    with ThreadPoolExecutor(8) as ex:
        bodies = list(ex.map(one, range(8)))
    assert [b["usage"]["completion_tokens"] for b in bodies] == [5 + i for i in range(8)]
    m = client.get("/metrics").json()
    assert m["running"] == 0 and m["free_gpu_blocks"] == m["total_gpu_blocks"]


def test_bad_request(client):
    r = client.post("/v1/completions", json={"prompt": "x", "max_tokens": 10_000})
    assert r.status_code == 400
