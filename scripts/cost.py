"""Night 10: what does invariance cost? The same traffic through three modes (see exact.MODES), 28 adapters resident (8 trained, 20 synthetic).

full     192 requests waiting at time 0: the GPU is always busy, so tokens per second is the engine's capacity. This gives Y%
rate6    180 Poisson arrivals at 6 per second: what a user notices
step     time of one step for a few batch shapes: where the cost comes from
Order: there and back again. A GPU that slowly heats up then treats all modes alike.
"""
import sys, time
import torch
from invariant import trace
from invariant.exact import MODES
from invariant.kv import BlockManager
from invariant.load import drive, poisson_requests, zipf_adapters
from invariant.lora import HostStore
from invariant.scheduler import Engine
from invariant.stats import summarize
from scripts.check_engine import M
from scripts.paging_sweep import NAMES, prompts, timed
SEED, SHAPES = 31, [("1 decode", [1]), ("8 decodes", [1] * 8), ("64 decodes", [1] * 64), ("one prompt of 500", [500]), ("64 decodes and a prompt of 500", [1] * 64 + [500])]


def traffic(m, store, name, n, rate, mode, rep):
    m.mgr = BlockManager(4000, 16); pool = store.pool(m.slots); e = Engine(m, pool=pool); reqs = poisson_requests(prompts(), rate or 1, n, SEED); zipf_adapters(reqs, NAMES[:28], 1.0, SEED)
    for r in reqs: r.arrival = r.arrival if rate else 0.0
    tr = trace.Trace(f"results/cost/{mode}_{name}_{rep}.jsonl", "cost", {"mode": mode, "what": name, "rep": rep, "n": n, "rate": rate, "seed": SEED, "slots": 28, "blocks": 4000}); steps = drive(e, reqs)
    for r in reqs: tr.write({"rid": r.rid, "arrival": r.arrival, "adapter": r.adapter, "prompt": len(r.prompt), "max_new": r.max_new, "tokens": r.out, "times": [round(t, 5) for t in r.times]})
    tr.write({"steps": steps, "free_at_end": len(m.mgr.free)}); tr.close(); print(mode, name, rep, summarize([{"arrival": r.arrival, "times": r.times} for r in reqs]), flush=True); time.sleep(10)


def steps(m, mode, rep):
    tr = trace.Trace(f"results/cost/{mode}_step_{rep}.jsonl", "cost", {"mode": mode, "what": "step", "rep": rep})
    for name, sizes in SHAPES:
        m.mgr = BlockManager(4000, 16); old = [i for i, n in enumerate(sizes) if n == 1]
        for i in range(0, len(old), 8): m.step([(j, [5] * 120) for j in old[i:i + 8]], slots=[j % 28 for j in old[i:i + 8]])
        def f():
            m.step([(i, [7] * n) for i, n in enumerate(sizes)], slots=[i % 28 for i in range(len(sizes))])
            for i, n in enumerate(sizes): n > 1 and m.mgr.release(i)
        tr.write({"shape": name, "ms": timed(f, 12)})
    tr.close()


def main():
    torch.cuda.set_per_process_memory_fraction(0.80); store = None; order = ["standard", "paged", "invariant", "invariant", "paged", "standard"]
    for k, mode in enumerate(order):
        m = MODES[mode](M, 4000, adapter_slots=28); store = store or HostStore([f"adapters/{n}" for n in NAMES[:28]], m.cfg); rep = order[:k].count(mode)
        for i in range(30): m.step([(-1, [1] * 8)], slots=[i % 28])
        m.mgr.release(-1); steps(m, mode, rep); traffic(m, store, "full", 192, None, mode, rep)
        if rep == 0: traffic(m, store, "rate6", 180, 6, mode, rep)
        del m; torch.cuda.empty_cache()


if __name__ == "__main__": main()
