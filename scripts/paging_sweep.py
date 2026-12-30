"""Night 7: paging. Usage: calibrate | predict | sweep | peft

calibrate  measure the constants of the model (step time against batch size, one prompt, copy speed)
predict    write the predictions. Committed to git BEFORE the sweep is run
sweep      the real engine, Poisson arrivals, Zipf popularity over 256 adapters
peft       the same traffic for our engine and for PEFT with adapter swapping, at a rate PEFT has some chance of serving
"""
import json, random, statistics, sys, time
import torch
from invariant import trace
from invariant.kv import BlockManager
from invariant.load import drive, poisson_requests, zipf_adapters
from invariant.lora import GROUPS, HostStore, layout
from invariant.model import Model
from invariant.paging_model import predict
from invariant.scheduler import Engine
from invariant.stats import summarize
from scripts.check_adapters import TASKS
from scripts.check_engine import M
NAMES = TASKS + [f"syn{i:03d}" for i in range(248)]; N, SEED, RATE, BLOCKS = 180, 21, 6, 4000
SETTINGS = [(28, 1.0), (24, 1.0), (20, 1.0), (16, 1.0), (12, 1.0), (8, 1.0), (28, 0.0), (28, 1.5)]     # (slots, Zipf exponent)
CAL, PRED = "results/pcie/calibration.jsonl", "results/pcie/prediction.json"


def prompts(): return trace.load("results/reference/fp32.jsonl")[1]


def timed(f, n=15):
    x = []
    for i in range(n + 3): torch.cuda.synchronize(); a = time.perf_counter(); f(); torch.cuda.synchronize(); x.append((time.perf_counter() - a) * 1e3)
    return [round(v, 3) for v in x[3:]]


def calibrate():
    m = Model(M, 2000, adapter_slots=28); s = HostStore([f"adapters/{n}" for n in NAMES[:28]], m.cfg); tr = trace.Trace(CAL, "calibration", {"slots": 28})
    for i, n in enumerate(NAMES[:28]): m.slots.load(i, *s.get(n))
    for _ in range(30): m.step([(-1, [1])], slots=[0])
    m.mgr.release(-1); ps = sorted(prompts(), key=lambda r: len(r["prompt_tokens"])); L = [len(r["prompt_tokens"]) for r in ps]
    for B in (4, 8, 16, 32, 48, 64, 64, 48, 32, 16, 8, 4):              # up and down, so slow drift cancels
        m.mgr = BlockManager(2000, 16); m.step([(i, [5] * 100) for i in range(B)], slots=[0] * B)
        tr.write({"kind": "step", "batch": B, "ms": timed(lambda: m.step([(i, [7]) for i in range(B)], slots=[i % 28 for i in range(B)]))})
        k = [100]
        def both(): k[0] += 1; m.step([(i, [7]) for i in range(B)] + [(k[0], [5] * round(statistics.mean(L)))], slots=[i % 28 for i in range(B)] + [3]); m.mgr.release(k[0])
        tr.write({"kind": "step_with_prompt", "batch": B, "ms": timed(both, 8)})
    tr.write({"kind": "load", "bytes": m.slots.flat[0].nbytes, "ms": timed(lambda: (m.slots.load(5, *s.get(NAMES[5])), m.slots.stream.synchronize()), 40)}); print(tr.close()[:16])


def constants():
    """Least-squares line through the step times; medians for the rest."""
    rows = trace.load(CAL, timed=True)[1]; pts = [(r["batch"], x) for r in rows if r["kind"] == "step" for x in r["ms"]]
    mx, my = statistics.mean(a for a, _ in pts), statistics.mean(b for _, b in pts); k = sum((a - mx) * (b - my) for a, b in pts) / sum((a - mx) ** 2 for a, _ in pts)
    med = lambda kind, B: statistics.median(x for r in rows if r["kind"] == kind and r["batch"] == B for x in r["ms"]); ld = rows[-1]
    return {"adapters": 256, "max_running": 64, "mean_new_tokens": 72, "step_ms": round(my - k * mx, 2), "step_ms_per_request": round(k, 3),
            "prompt_ms": round(statistics.median(med("step_with_prompt", B) - med("step", B) for B in (16, 32, 48)), 2),
            "adapter_bytes": ld["bytes"], "bytes_per_s": round(ld["bytes"] / statistics.median(ld["ms"]) * 1e3)}


def run(m, store, name, rate, n, slots, s, settings):
    from invariant.lora import Slots
    if m.slots is None or m.slots.num != slots: m.slots = None; torch.cuda.empty_cache(); m.slots = Slots(m.cfg, slots)
    m.mgr = BlockManager(BLOCKS, 16); pool = store.pool(m.slots); e = Engine(m, pool=pool); reqs = poisson_requests(prompts(), rate, n, SEED); zipf_adapters(reqs, NAMES, s, SEED)
    tr = trace.Trace(f"results/pcie/{name}.jsonl", "paging_load", {"rate": rate, "n": n, "seed": SEED, "slots": slots, "zipf": s, "adapters": len(NAMES), "blocks": BLOCKS} | settings)
    steps = drive(e, reqs); save(tr, reqs, {"steps": steps, "pool": pool.stats, "free_at_end": len(m.mgr.free), "preemptions": e.sched.preemptions}); print(name, pool.stats, "max running", max(x[2] for x in steps), flush=True); time.sleep(12)


def save(tr, reqs, extra):
    for r in reqs: tr.write({"rid": r.rid, "arrival": r.arrival, "adapter": r.adapter, "prompt": len(r.prompt), "max_new": r.max_new, "tokens": r.out, "times": [round(t, 5) for t in r.times]})
    tr.write(extra); tr.close(); print(summarize([{"arrival": r.arrival, "times": r.times} for r in reqs]), flush=True)


class PEFT:
    """Hugging Face + PEFT. A batch shares one adapter: take the oldest request and everyone waiting for the same adapter.
    Made as fast as is fair: adapters wait in pinned RAM and are copied into one loaded PEFT adapter, no files, no module surgery."""
    def __init__(self, store):
        from peft import PeftModel
        from scripts.bench import HF
        self.hf = HF(); self.store = store; self.hf.m = PeftModel.from_pretrained(self.hf.m, f"adapters/{NAMES[8]}", autocast_adapter_dtype=False).eval(); lay, _ = layout(Model_cfg(), 16)
        ps = dict(self.hf.m.named_parameters()); self.dst = [(ps[f"base_model.model.model.{n}.lora_{w}.default.weight"], at, sh) for (n, w), (at, sh) in lay.items()]; self.now, self.swaps = None, []

    def swap(self, name):
        if name == self.now: return
        flat, _ = self.store.get(name); t = time.perf_counter()
        with torch.inference_mode():
            for p, at, (a, b) in self.dst: p.data.copy_(flat[at:at + a * b].view(a, b), non_blocking=True)
        torch.cuda.synchronize(); self.now = name; self.swaps.append(round((time.perf_counter() - t) * 1e3, 2))

    def run(self, reqs):
        self.swaps, batches, wait, i, t0 = [], [], [], 0, time.perf_counter(); clock = lambda: time.perf_counter() - t0
        while i < len(reqs) or wait:
            while i < len(reqs) and reqs[i].arrival <= clock(): wait.append(reqs[i]); i += 1
            if not wait: time.sleep(max(0, reqs[i].arrival - clock())); continue
            b = [r for r in wait if r.adapter == wait[0].adapter][:64]; wait = [r for r in wait if r not in b]; self.swap(b[0].adapter); batches.append(len(b)); self.hf.generate(b, clock)
        return {"batches": batches, "swap_ms": self.swaps}


def Model_cfg():
    from invariant.model import Config
    return Config.load(M)


def main(what):
    torch.cuda.set_per_process_memory_fraction(0.80)
    if what == "calibrate": return calibrate()
    if what == "predict":
        c = constants(); p = {"constants": c, "predictions": [predict(c, RATE, k, s) for k, s in SETTINGS]}; open(PRED, "w", newline="\n").write(json.dumps(p, indent=1) + "\n"); trace.register(PRED)
        print(c); [print(x) for x in p["predictions"]]; return
    if what in ("peft", "peft_only"):               # peft_only: rerun the PEFT side, for example after a run that swapped
        n, rate = 40, 1
        if what == "peft":
            store = HostStore([f"adapters/{n}" for n in NAMES], Model_cfg()); m = Model(M, BLOCKS)
            run(m, store, "ours_vs_peft", rate, 20, 28, 1.0, {"warmup": True})
            run(m, store, "ours_vs_peft", rate, n, 28, 1.0, {"system": "ours"}); del m, store; torch.cuda.empty_cache()
        warm = poisson_requests(prompts(), 8, 3, 1); zipf_adapters(warm, NAMES, 1.0, 1); reqs = poisson_requests(prompts(), rate, n, SEED); zipf_adapters(reqs, NAMES, 1.0, SEED)
        used = sorted({r.adapter for r in warm + reqs})     # all 256 next to Hugging Face made the machine swap. PEFT never touches the others anyway
        x = PEFT(HostStore([f"adapters/{a}" for a in used], Model_cfg())); x.run(warm)
        tr = trace.Trace("results/pcie/peft_swap.jsonl", "paging_load", {"rate": rate, "n": n, "seed": SEED, "zipf": 1.0, "adapters": len(NAMES), "system": "peft_swap"}); extra = x.run(reqs); save(tr, reqs, extra); return
    m = Model(M, BLOCKS); store = HostStore([f"adapters/{n}" for n in NAMES], m.cfg)
    run(m, store, "s28_z1.0", RATE, 30, 28, 1.0, {})                    # warm-up, overwritten by the first real run
    for k, s in SETTINGS: run(m, store, f"s{k}_z{s}", RATE, N, k, s, {})


if __name__ == "__main__": main(sys.argv[1])
