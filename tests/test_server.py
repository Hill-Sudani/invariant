"""The HTTP layer over a real socket, with the fake model from test_scheduler."""
import json, socket, threading, time
import httpx, pytest, uvicorn
from invariant.scheduler import Engine, Request
from invariant.server import MODEL_NAME, Detokenizer, create_app
from tests.test_scheduler import FakeModel, truth


class Tok:
    """Token t is one byte, t % 256, so many characters span several tokens."""
    def encode(self, s): return list(s.encode())
    def decode(self, ids, **_): return bytes(i % 256 for i in ids).decode("utf8", "replace")
    def apply_chat_template(self, m, **_): return {"input_ids": self.encode(m[-1]["content"])}


class Slow(FakeModel):
    delay = 0.0
    def step(self, w): time.sleep(self.delay); return super().step(w)


@pytest.fixture
def srv():
    model = Slow(200, 4); eng = Engine(model); app = create_app(eng, Tok())
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    u = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error")); th = threading.Thread(target=u.run, daemon=True); th.start()
    while not u.started: time.sleep(0.01)
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=20) as c: yield c, eng, model, app
    u.should_exit = True; th.join(5)


def stream(c, path, body):
    with c.stream("POST", path, json=body | {"stream": True}) as r:
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
        ev = [l[6:] for l in r.iter_lines() if l.startswith("data: ")]
    assert ev[-1] == "[DONE]"; return [json.loads(e) for e in ev[:-1]]


def test_stream_has_every_token_in_order(srv):
    ev = stream(srv[0], "/v1/completions", {"prompt": [1, 2, 3], "max_tokens": 20})
    assert [e["choices"][0]["token_id"] for e in ev] == truth(Request(0, [1, 2, 3], 20))
    assert [e["choices"][0]["finish_reason"] for e in ev] == [None] * 19 + ["length"]


def test_streamed_text_equals_whole_text(srv):
    b = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 40}
    parts = "".join(e["choices"][0]["delta"]["content"] for e in stream(srv[0], "/v1/chat/completions", b))
    r = srv[0].post("/v1/chat/completions", json=b).json()
    assert parts == r["choices"][0]["message"]["content"] and r["usage"] == {"prompt_tokens": 5, "completion_tokens": 40, "total_tokens": 45}


def test_split_character_is_held_back():
    d = Detokenizer(Tok()); b = "é€".encode(); assert [d.push(x) for x in b] == ["", "é", "", "", "€"]


def test_parallel_clients_do_not_mix(srv):
    got = {}
    def go(i): got[i] = [e["choices"][0]["token_id"] for e in stream(srv[0], "/v1/completions", {"prompt": [i, i + 1], "max_tokens": 15})]
    ts = [threading.Thread(target=go, args=(i,)) for i in range(24)]; [t.start() for t in ts]; [t.join() for t in ts]
    for i in range(24): assert got[i] == truth(Request(0, [i, i + 1], 15))


@pytest.mark.parametrize("body,code", [({"prompt": [1], "temperature": 0.7}, 400), ({"prompt": [1], "model": "nope"}, 404), ({"prompt": []}, 400),
                                       ({"prompt": [1], "max_tokens": 0}, 422), ({"prompt": [1] * 700, "max_tokens": 300}, 400)])
def test_bad_requests(srv, body, code): assert srv[0].post("/v1/completions", json=body).status_code == code


def test_disconnect_frees_memory(srv):
    c, eng, model, _ = srv; model.delay = 0.02
    with c.stream("POST", "/v1/completions", json={"prompt": [1, 2], "max_tokens": 500, "stream": True}) as r: next(r.iter_lines())
    for _ in range(200):
        if not eng.busy(): break
        time.sleep(0.02)
    assert not eng.busy() and len(eng.sched.mgr.free) == 200 and "invariant_aborted_total 1" in c.get("/metrics").text


def test_engine_failure_is_reported(srv):
    c, _, model, _ = srv; model.step = lambda w: 1 / 0
    assert c.post("/v1/completions", json={"prompt": [1]}).status_code == 500 and c.get("/health").status_code == 503
    assert c.post("/v1/completions", json={"prompt": [1]}).status_code == 500      # and later requests do not hang


def test_metrics(srv):
    stream(srv[0], "/v1/completions", {"prompt": [1], "max_tokens": 5}); m = srv[0].get("/metrics").text
    assert "invariant_tokens_total 5" in m and 'invariant_ttft_seconds{quantile="0.99"}' in m


def test_adapter_is_chosen_by_model_name():
    from invariant.pool import AdapterPool
    from tests.test_pool import LoraModel, truth as lora_truth
    m = LoraModel(200, 4, 2); app = create_app(Engine(m, pool=AdapterPool(2, ["x", "y", "z"], m.load)), Tok())
    from fastapi.testclient import TestClient
    with TestClient(app) as c:
        assert [d["id"] for d in c.get("/v1/models").json()["data"]] == [MODEL_NAME, "x", "y", "z"]
        for a in ("x", "y", "z", MODEL_NAME):
            b = {"model": a, "prompt": [1, 2], "max_tokens": 6}; want = lora_truth(Request(0, [1, 2], 6, adapter=None if a == MODEL_NAME else a))
            assert [e["choices"][0]["token_id"] for e in stream(c, "/v1/completions", b)] == want
        assert c.post("/v1/completions", json={"model": "nope", "prompt": [1]}).status_code == 404 and "invariant_adapter_misses_total 3" in c.get("/metrics").text
