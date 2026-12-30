"""Night 6: 256 adapters in host RAM, 28 slots on the GPU. Is every request served by its own adapter?

1. Two rounds of one request per adapter, each in shuffled order, so evicted adapters have to come back, through the real scheduler, pool and model.
2. Every time a slot is filled, its bytes on the GPU are compared with the original after the step that ran next to the copy.
3. 32 of the requests are run again alone. Standard mode may change a token at a near-tie, but nowhere else.
"""
import json, random, time
import torch
from invariant import trace
from invariant.kv import BlockManager
from invariant.lora import HostStore
from invariant.model import Model
from invariant.scheduler import Engine, Request
from scripts.check_adapters import TASKS
from scripts.check_engine import LIMITS, M
SLOTS, SEED = 28, 3


def main():
    torch.cuda.set_per_process_memory_fraction(0.80); rng = random.Random(SEED)
    names = TASKS + [f"syn{i:03d}" for i in range(248)]
    m = Model(M, 4000, adapter_slots=SLOTS); t0 = time.time(); store = HostStore([f"adapters/{n}" for n in names], m.cfg); print(f"host store: {sum(p.nbytes for p in store.parts)/1e9:.2f} GB, {time.time()-t0:.0f} s", flush=True)
    pool = store.pool(m.slots); fresh, real = [], pool.load
    def load(n, s): real(n, s); fresh.append((n, s))
    pool.load = load
    prompts = trace.load("results/reference/fp32.jsonl")[1]; order = rng.sample(names, len(names)) + rng.sample(names, len(names))
    reqs = [Request(i, rng.choice(prompts)["prompt_tokens"], rng.randint(4, 12), adapter=n) for i, n in enumerate(order)]
    e = Engine(m, pool=pool); same = checked = most = 0
    for r in reqs: e.sched.submit(r)
    while e.busy():
        fresh.clear(); e.step(time.perf_counter); pool.check(); most = max(most, len({r.adapter for r in e.sched.running}))
        for n, s in {s: (n, s) for n, s in fresh}.values(): checked += 1; same += torch.equal(m.slots.flat[s].cpu(), store.get(n)[0])
    tr = trace.Trace("results/engine/paging.jsonl", "paging", {"adapters": len(names), "trained": len(TASKS), "slots": SLOTS, "seed": SEED, "near_tie_margin": LIMITS["near_tie_margin"]})
    alone = set(rng.sample(range(len(reqs)), 24)) | {r.rid for r in reqs[256:] if r.adapter in TASKS}
    for r in reqs:
        rec = {"rid": r.rid, "adapter": r.adapter, "tokens": r.out, "max_new": r.max_new}
        if r.rid in alone:
            m.slots.load(0, *store.get(r.adapter)); feed, toks, mar = r.prompt, [], []
            while len(toks) < r.max_new:
                a = m.step([(0, feed)], slots=[0])[0].topk(2); toks.append(int(a.indices[0])); mar.append(float(a.values[0] - a.values[1])); feed = [toks[-1]]
            m.mgr.release(0); d = next((i for i in range(r.max_new) if toks[i] != r.out[i]), None); rec |= {"alone": toks, "margin_there": None if d is None else mar[d]}
        tr.write(rec)
    tr.write({"pool": pool.stats, "slots_checked": checked, "slots_identical": same, "most_adapters_running": most, "free_blocks": len(m.mgr.free), "blocks": m.mgr.num_blocks})
    print(json.dumps(pool.stats), f"slots identical {same}/{checked}, most adapters running {most}, peak MB {torch.cuda.max_memory_allocated()//10**6}"); print("trace", tr.close()[:16])


if __name__ == "__main__": main()
