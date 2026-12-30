"""OpenAI-style HTTP API with streaming (server-sent events).

Two worlds that must not block each other:
    asyncio thread   many slow network clients
    engine thread    the only code that touches the GPU
They share nothing but queues, so there are no locks around GPU state.
"""
import asyncio, itertools, json, queue, threading, time, traceback
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request as HTTPRequest
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field
from invariant.scheduler import Engine, Request
from invariant.stats import pct

MODEL_NAME = "qwen2.5-0.5b-instruct"


class EngineThread:
    def __init__(self, engine: Engine):
        self.engine, self.inbox, self.listeners = engine, queue.Queue(), {}
        self.ids, self.error, self.stopping = itertools.count(), None, False
        self.done, self.counters = [], {"requests": 0, "finished": 0, "aborted": 0, "rejected": 0, "tokens": 0}
        self.thread = threading.Thread(target=self._run, daemon=True); self.thread.start()

    # called from asyncio
    def submit(self, req, loop):
        q = asyncio.Queue(); self.inbox.put(("add", req, lambda item: loop.call_soon_threadsafe(q.put_nowait, item))); return q
    def cancel(self, rid): self.inbox.put(("abort", rid, None))
    def stop(self): self.stopping = True; self.inbox.put(None); self.thread.join(5)

    # everything below runs on the engine thread
    def _handle(self, msg):
        if msg is None: return
        kind, x, send = msg
        if kind == "abort":
            if self.engine.sched.abort(x): self.counters["aborted"] += 1
            self.listeners.pop(x, None); return
        try: self.engine.sched.submit(x)
        except ValueError as e: self.counters["rejected"] += 1; send(e); return
        self.counters["requests"] += 1; self.listeners[x.rid] = (x, send)

    def _run(self):
        try:
            while not self.stopping:
                if not self.engine.busy(): self._handle(self.inbox.get())       # sleep until there is work
                while not self.inbox.empty(): self._handle(self.inbox.get())
                for r, t in self.engine.step(time.perf_counter):
                    self.counters["tokens"] += 1
                    if r.rid not in self.listeners: continue
                    self.listeners[r.rid][1]((t, r.finish_reason))
                    if r.finish_reason:
                        del self.listeners[r.rid]; self.counters["finished"] += 1
                        self.done = (self.done + [r])[-1000:]
        except Exception as e:      # a dead engine must fail loudly, not leave clients hanging
            traceback.print_exc(); self.error = e
            for _, send in self.listeners.values(): send(RuntimeError("engine failed"))
            while not self.stopping:
                m = self.inbox.get()
                if m and m[0] == "add": m[2](RuntimeError("engine failed"))


class Detokenizer:
    """Turns tokens into text pieces. A character can span several tokens, so hold back until it is complete."""
    def __init__(self, tok): self.tok, self.ids, self.sent = tok, [], 0
    def push(self, t, final=False):
        self.ids.append(t); text = self.tok.decode(self.ids, skip_special_tokens=True)
        if text.endswith("\ufffd") and not final: return ""
        piece, self.sent = text[self.sent:], len(text); return piece


class Common(BaseModel):
    model: str = MODEL_NAME
    max_tokens: int = Field(64, ge=1, le=4096)
    temperature: float = 0.0
    stream: bool = False
    ignore_eos: bool = False            # same extension name as vLLM: fixed-length answers for benchmarks
class Completion(Common): prompt: str | list[int]
class Chat(Common): messages: list[dict]


def create_app(engine: Engine, tok, eos=frozenset()):
    @asynccontextmanager
    async def life(app):
        app.state.et = EngineThread(engine); yield; app.state.et.stop()
    app = FastAPI(title="Invariant", lifespan=life); names = engine.sched.pool.known if engine.sched.pool else ()

    async def serve(body, ids, http, chat):
        adapter = None if body.model == MODEL_NAME else body.model          # an adapter is chosen by its name, as in vLLM
        if adapter and adapter not in names: raise HTTPException(404, f"unknown model {body.model!r}")
        if body.temperature != 0: raise HTTPException(400, "only greedy decoding is supported: temperature must be 0")
        et = app.state.et; rid = next(et.ids); kind = "chat.completion" if chat else "text_completion"
        r = Request(rid, ids, body.max_tokens, arrival=time.perf_counter(), adapter=adapter, stop=frozenset() if body.ignore_eos else eos)
        q, de = et.submit(r, asyncio.get_running_loop()), Detokenizer(tok)
        first = await q.get()                           # errors surface before any response bytes are sent
        if isinstance(first, ValueError): raise HTTPException(400, str(first))
        if isinstance(first, Exception): raise HTTPException(500, str(first))
        head = {"id": f"inv-{rid}", "created": int(time.time()), "model": body.model}

        async def pieces():
            item, finished = first, False
            try:
                while True:
                    if isinstance(item, Exception): raise item
                    t, why = item; finished = why is not None
                    yield t, de.push(t, finished), why
                    if finished: return
                    item = await q.get()
            finally:
                if not finished: et.cancel(rid)         # client disconnected
        if body.stream:
            async def sse():
                try:
                    async for t, text, why in pieces():
                        c = {"index": 0, "finish_reason": why, "token_id": t} | ({"delta": {"content": text}} if chat else {"text": text})
                        yield f"data: {json.dumps(head | {'object': kind + '.chunk' if chat else kind, 'choices': [c]})}\n\n"
                    yield "data: [DONE]\n\n"
                except RuntimeError as e: yield f"data: {json.dumps({'error': {'message': str(e)}})}\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")
        text, why, n = "", None, 0
        async for _, piece, why in pieces():
            text += piece; n += 1
            if await http.is_disconnected(): break
        c = {"index": 0, "finish_reason": why} | ({"message": {"role": "assistant", "content": text}} if chat else {"text": text})
        return head | {"object": kind, "choices": [c], "usage": {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}}

    @app.post("/v1/completions")
    async def completions(b: Completion, http: HTTPRequest):
        return await serve(b, b.prompt if isinstance(b.prompt, list) else tok.encode(b.prompt), http, False)

    @app.post("/v1/chat/completions")
    async def chat(b: Chat, http: HTTPRequest):
        try: ids = tok.apply_chat_template(b.messages, add_generation_prompt=True, return_dict=True)["input_ids"]
        except Exception as e: raise HTTPException(400, f"bad messages: {e}")
        return await serve(b, list(ids), http, True)

    @app.get("/v1/models")
    async def models(): return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "local"} for n in [MODEL_NAME, *names]]}

    @app.get("/health")
    async def health():
        if app.state.et.error: raise HTTPException(503, "engine failed")
        return {"status": "ok"}

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics():
        et, s = app.state.et, engine.sched; out = {f"invariant_{k}_total": v for k, v in et.counters.items()}
        out |= {"invariant_preemptions_total": s.preemptions, "invariant_running": len(s.running), "invariant_waiting": len(s.waiting),
                "invariant_kv_blocks_free": len(s.mgr.free), "invariant_kv_blocks": s.mgr.num_blocks}
        if s.pool: out |= {f"invariant_adapter_{k}_total": v for k, v in s.pool.stats.items()} | {"invariant_adapters_on_gpu": len(s.pool.slot)}
        if et.done:
            ttft = [r.times[0] - r.arrival for r in et.done]; tpot = [(r.times[-1] - r.times[0]) / (len(r.times) - 1) for r in et.done if len(r.times) > 1]
            for p in (50, 99):
                out[f'invariant_ttft_seconds{{quantile="0.{p}"}}'] = round(pct(ttft, p), 5)
                if tpot: out[f'invariant_tpot_seconds{{quantile="0.{p}"}}'] = round(pct(tpot, p), 5)
        return "".join(f"{k} {v}\n" for k, v in out.items())
    return app


def main():
    import argparse, torch, uvicorn
    from transformers import AutoTokenizer
    from invariant.lora import HostStore
    from invariant.exact import MODES
    a = argparse.ArgumentParser(); a.add_argument("--port", type=int, default=8000); a.add_argument("--blocks", type=int, default=4000)
    a.add_argument("--adapters", nargs="*", default=[], help="PEFT folders"); a.add_argument("--slots", type=int, default=28)
    a.add_argument("--mode", choices=list(MODES), default="invariant", help="see exact.py"); a = a.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.80); path = "models/qwen2.5-0.5b-instruct"
    m = MODES[a.mode](path, a.blocks, adapter_slots=a.slots if a.adapters else 0); pool = HostStore(a.adapters, m.cfg).pool(m.slots) if a.adapters else None
    for _ in range(30): m.step([(-1, [1] * 8)])
    m.mgr.release(-1)
    eos = json.load(open(f"{path}/generation_config.json"))["eos_token_id"]
    app = create_app(Engine(m, pool=pool), AutoTokenizer.from_pretrained(path), frozenset(eos if isinstance(eos, list) else [eos]))
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")        # local only: there is no authentication


if __name__ == "__main__": main()
