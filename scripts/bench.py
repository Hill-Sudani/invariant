"""Night 4: latency vs load. The same seeded arrivals go to each system.

ours       our server over HTTP; timestamps are taken in the CLIENT process, so network and server overhead count
hf_static  Hugging Face model, static batching: take everyone waiting (up to 64), run until the longest answer is done.
           Kept as strong as is fair: no HTTP overhead, tokens count as delivered the moment they exist, warm GPU.
"""
import asyncio, json, os, subprocess, sys, time
import httpx
from invariant import trace
from invariant.load import poisson_requests
from invariant.stats import summarize
RATES, N, SEED, BLOCKS, PORT = [2, 4, 6, 8], 240, 11, 4000, 8123


def save(system, rate, reqs, extra):
    path = f"results/bench/{system}_r{rate}.jsonl"
    tr = trace.Trace(path, "bench", {"system": system, "rate": rate, "n": N, "seed": SEED, "blocks": BLOCKS, "max_batch": 64, "mode": "standard", "adapters": 0})
    for r in reqs: tr.write({"rid": r.rid, "arrival": r.arrival, "prompt": len(r.prompt), "max_new": r.max_new, "tokens": r.out, "times": [round(t, 5) for t in r.times]})
    tr.write(extra); tr.close(); print(system, rate, summarize([{"arrival": r.arrival, "times": r.times} for r in reqs]), flush=True)


async def http_run(reqs):
    lim = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}", timeout=300, limits=lim) as c:
        for _ in range(3): await c.post("/v1/completions", json={"prompt": [1] * 50, "max_tokens": 20, "ignore_eos": True})
        t0 = time.perf_counter()
        async def one(r):
            await asyncio.sleep(max(0, r.arrival - (time.perf_counter() - t0)))
            async with c.stream("POST", "/v1/completions", json={"prompt": r.prompt, "max_tokens": r.max_new, "stream": True, "ignore_eos": True}) as h:
                h.raise_for_status()
                async for l in h.aiter_lines():
                    if l.startswith("data: {"): r.times.append(time.perf_counter() - t0); r.out.append(json.loads(l[6:])["choices"][0]["token_id"])
        await asyncio.gather(*map(one, reqs))
        m = (await c.get("/metrics")).text
    return {l.split()[0]: float(l.split()[1]) for l in m.splitlines()}


class HF:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM
        self.t = torch; torch.cuda.set_per_process_memory_fraction(0.80)
        self.m = AutoModelForCausalLM.from_pretrained("models/qwen2.5-0.5b-instruct", dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
        self.batches = []

    def generate(self, batch, clock):
        t = self.t; L = max(len(r.prompt) for r in batch)
        ids = t.tensor([[0] * (L - len(r.prompt)) + r.prompt for r in batch], device="cuda")
        mask = t.tensor([[0] * (L - len(r.prompt)) + [1] * len(r.prompt) for r in batch], device="cuda")
        pos, past = (mask.cumsum(-1) - 1).clamp(min=0), None
        with t.inference_mode():
            for _ in range(max(r.max_new for r in batch)):
                o = self.m(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=past, use_cache=True, logits_to_keep=1); past = o.past_key_values
                nxt = o.logits[:, -1].argmax(-1); toks = nxt.tolist(); now = clock()
                for r, k in zip(batch, toks):
                    if len(r.out) < r.max_new: r.out.append(k); r.times.append(now)
                ids = nxt[:, None]; pos = pos[:, -1:] + 1; mask = t.cat([mask, mask.new_ones(len(batch), 1)], 1)

    def run(self, reqs):
        self.batches = []; t0 = time.perf_counter(); clock = lambda: time.perf_counter() - t0; i, wait = 0, []
        while i < len(reqs) or wait:
            while i < len(reqs) and reqs[i].arrival <= clock(): wait.append(reqs[i]); i += 1
            if not wait: time.sleep(max(0, reqs[i].arrival - clock())); continue
            b, wait = wait[:64], wait[64:]; self.batches.append(len(b)); self.generate(b, clock)
        return {"batches": self.batches}


def main():
    prompts = trace.load("results/reference/fp32.jsonl")[1]; mk = lambda rate: poisson_requests(prompts, rate, N, SEED)
    which = sys.argv[1:] or ["ours", "hf_static"]
    if "ours" in which:
        srv = subprocess.Popen([sys.executable, "-m", "invariant.server", "--port", str(PORT), "--blocks", str(BLOCKS)])
        try:
            for _ in range(240):
                try: httpx.get(f"http://127.0.0.1:{PORT}/health").raise_for_status(); break
                except httpx.HTTPError: time.sleep(0.5); assert srv.poll() is None, "server died"
            for rate in RATES:
                rs = mk(rate); m = asyncio.run(http_run(rs)); assert m["invariant_kv_blocks_free"] == BLOCKS
                save("ours", rate, rs, {"server_metrics": m}); time.sleep(20)
        finally: srv.terminate(); srv.wait(20)
    if "hf_static" in which:
        hf = HF(); warm = mk(8)[:8]; hf.run(warm)
        for rate in RATES: rs = mk(rate); x = hf.run(rs); save("hf_static", rate, rs, x); time.sleep(20)


if __name__ == "__main__": main()
