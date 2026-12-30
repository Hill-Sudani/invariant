"""Night 8 (and 10): how often does the company a request keeps change its answer?

    python scripts/divergence.py RUN [shard/of]        each run writes results/divergence/{mode}_{RUN}[_shard].jsonl

512 prompts, 64 greedy tokens each. Each prompt always has the same adapter (one of the 8 trained ones, or the base model).
alone      one request at a time                       alone2     the first 64 again: does the machine even agree with itself?
batch8/64  fixed groups that run in step               served     Poisson arrivals through the real scheduler, 8 per second
padded     alone, but every decode step is filled up to 64 rows with dummy requests (first 128 prompts): the cheap fix people suggest
stress     256 prompts at once through a server that is far too small: 120 KV blocks (requests get preempted and recomputed),
           3 slots for 8 adapters (evicted and reloaded into other slots), 200 tokens per step (prompts arrive in pieces).
           Requests come in waves of three adapters: with all nine mixed, the slots would limit the batch to 3 and memory would never run out
crowd      what "padded" must be compared with: the same 128 prompts in real batches of 64, each prompt still read in a step of its own,
           so both runs use the same shapes for every matmul. Whatever still differs, padding rows cannot fix
"""
import json, random, sys, time
from concurrent.futures import ThreadPoolExecutor
import torch
from transformers import AutoTokenizer
from invariant import trace
from invariant.exact import MODES
from invariant.lora import HostStore
from invariant.scheduler import Engine, Request
from scripts.check_adapters import TASKS
from scripts.check_engine import M, fragment
N, NEW, SEED, FILE = 512, 64, 8, "data/prompts512.jsonl"
HASH = ThreadPoolExecutor(6)


def make_prompts(src="../qlora-finetuning/data/databricks-dolly-15k.jsonl"):
    tok, rng, out = AutoTokenizer.from_pretrained(M), random.Random(20261230), []; rows = [json.loads(l) for l in open(src, encoding="utf8")]
    for i in rng.sample(range(len(rows)), len(rows)):
        t = rows[i]["instruction"] + ("\n\n" + rows[i]["context"] if rows[i]["context"] else "")
        ids = tok.apply_chat_template([{"role": "user", "content": t}], add_generation_prompt=True, return_dict=True)["input_ids"]
        if len(ids) <= 512: out.append({"id": len(out), "dolly_index": i, "adapter": ([None] + TASKS)[len(out) % 9], "prompt_tokens": ids})
        if len(out) == N: break
    open(FILE, "w", newline="\n").write("".join(json.dumps(r) + "\n" for r in out))


def shas(logits): c = logits.cpu(); return list(HASH.map(lambda l: trace.tensor_sha(l)[:24], c))


def lockstep(m, slot, reqs, pad=0, most=1024):
    """Prompts first (at most 1024 tokens per step), then everyone decodes together. -> {id: (tokens, hashes)}"""
    got = {r["id"]: ([], []) for r in reqs}; parts = [[]]
    for r in reqs:
        if parts[-1] and sum(len(x["prompt_tokens"]) for x in parts[-1]) + len(r["prompt_tokens"]) > most: parts.append([])
        parts[-1].append(r)
    dummy = [-1 - i for i in range(pad - len(reqs))]
    if dummy: m.step([(d, [5] * 100) for d in dummy[:10]]); [m.step([(d, [5] * 100) for d in dummy[i:i + 10]]) for i in range(10, len(dummy), 10)]
    def do(rs, feed):
        out = m.step(feed + ([(d, [7]) for d in dummy] if len(feed[0][1]) == 1 else []), slots=[slot[r["adapter"]] for r in rs] + ([None] * len(dummy) if len(feed[0][1]) == 1 else []))[:len(rs)]
        for r, t, h in zip(rs, out.argmax(-1).tolist(), shas(out)): got[r["id"]][0].append(t); got[r["id"]][1].append(h)
    for p in parts: do(p, [(r["id"], r["prompt_tokens"]) for r in p])
    for _ in range(NEW - 1): do(reqs, [(r["id"], [got[r["id"]][0][-1]]) for r in reqs])
    for s in list(m.mgr.seqs): m.mgr.release(s)
    return got


def served(m, slot, reqs, rate=8.0, pool=None, **limits):
    """The real thing: arrivals over time, prompts and decodes mixed, batches that change every step."""
    rng, t, todo = random.Random(SEED), 0.0, []; got = {r["id"]: ([], []) for r in reqs}
    for r in reqs: t += rng.expovariate(rate) if rate else 0.0; todo.append(Request(r["id"], r["prompt_tokens"], NEW, arrival=t, adapter=r["adapter"]))
    class Tap:                          # keeps the logits of the step the engine just ran
        mgr = m.mgr
        def step(self, feed, slots): self.ids, self.out = [i for i, _ in feed], m.step(feed, slots=slots); return self.out
    class Resident:                     # all adapters fit, so no paging here: this study is about batching
        known, stats = slot, {}; acquire = staticmethod(lambda n: True); release = prefetch = staticmethod(lambda n: None)
    Resident.slot = slot; tap = Tap(); e = Engine(tap, pool=pool or Resident, **limits); t0 = time.perf_counter(); clock = lambda: time.perf_counter() - t0; sizes = []
    while todo or e.busy():
        while todo and todo[0].arrival <= clock(): e.sched.submit(todo.pop(0))
        if not e.busy(): time.sleep(max(0, todo[0].arrival - clock())); continue
        new = e.step(clock); row = {i: k for k, i in enumerate(tap.ids)}; sizes.append(len(row))
        if new:
            for (r, t), h in zip(new, shas(tap.out[[row[r.rid] for r, _ in new]])): got[r.rid][0].append(t); got[r.rid][1].append(h)
    return got, {"batch_p50": sorted(sizes)[len(sizes) // 2], "batch_max": max(sizes), "preemptions": e.sched.preemptions, "pool": e.sched.pool.stats}


def main(run, shard="0/1", mode="standard"):
    torch.cuda.set_per_process_memory_fraction(0.80 if shard == "0/1" else 0.40); k, of = map(int, shard.split("/"))
    rows = [json.loads(l) for l in open(FILE)]; alone = run in ("alone", "alone2", "padded")
    m = MODES[mode](M, {"alone": 300, "alone2": 300, "padded": 900, "batch8": 900, "stress": 120}.get(run, 2400), adapter_slots=3 if run == "stress" else 8); fragment(m); store = HostStore([f"adapters/{t}" for t in TASKS], m.cfg); slot = {None: None}
    for i, t in enumerate(TASKS if run != "stress" else []): slot[t] = i; m.slots.load(i, *store.get(t))
    rows = rows[:{"alone2": 64, "padded": 128, "crowd": 128, "stress": 256}.get(run, N)]; size = 1 if alone else 64 if run == "crowd" else int(run[5:]) if run.startswith("batch") else N; groups = [rows[i:i + size] for i in range(0, len(rows), size)][k::of]
    if run == "stress": rows.sort(key=lambda r: (r["id"] // 72, r["id"] % 9 // 3, r["id"])); groups = [rows]
    tr = trace.Trace(f"results/divergence/{mode}_{run}{'' if of == 1 else f'_{k}'}.jsonl", "divergence", {"mode": mode, "run": run, "shard": k, "of": of, "new_tokens": NEW, "prompts_sha": trace.sha256_file(FILE),
                     "adapter_sha": {t: trace.sha256_file(f"adapters/{t}/adapter_model.safetensors") for t in TASKS}}); extra, t0 = {}, time.time()
    for g in groups:
        if run == "served": got, extra = served(m, slot, g)
        elif run == "stress": got, extra = served(m, slot, g, None, store.pool(m.slots), max_tokens=200)
        else: got = lockstep(m, slot, g, 64 if run == "padded" else 0, 0 if run == "crowd" else 1024)
        for r in g: tr.write({"id": r["id"], "adapter": r["adapter"], "tokens": got[r["id"]][0], "sha": got[r["id"]][1]})
    tr.write({"seconds": round(time.time() - t0, 1)} | extra); print(mode, run, shard, f"{time.time()-t0:.0f} s", extra, tr.close()[:16], flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "prompts": make_prompts()
    else: main(*sys.argv[1:])
