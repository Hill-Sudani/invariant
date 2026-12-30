"""PRD D4: which KV block size? Same 32-request workload at each size; run order alternates to cancel heat drift."""
import random, statistics, time, torch
from invariant import trace
from invariant.model import Model
from scripts.check_engine import M, fragment
SIZES, SLOTS, REPS, STEPS = [1, 8, 16, 32, 64, 128], 40960, 4, 48


def main():
    torch.cuda.set_per_process_memory_fraction(0.80)
    rows = trace.load("results/reference/fp32.jsonl")[1][:32]
    tr = trace.Trace("results/engine/block_sweep.jsonl", "block_sweep", {"sizes": SIZES, "slots": SLOTS, "requests": 32})
    m = Model(M, SLOTS, block_size=1)            # one model; only the bookkeeping changes between sizes
    from invariant.kv import BlockManager
    for rep in range(-1, REPS):                  # rep -1 is warm-up and is not recorded
        for bs in (SIZES if rep % 2 == 0 else SIZES[::-1]):
            m.mgr = BlockManager(SLOTS // bs, bs); fragment(m, rep + 1)
            out = m.step([(r["id"], r["prompt_tokens"]) for r in rows]); ts = []
            for t in range(STEPS):
                nxt = out.argmax(-1).tolist(); torch.cuda.synchronize(); t0 = time.perf_counter()
                out = m.step([(r["id"], [n]) for r, n in zip(rows, nxt)]); torch.cuda.synchronize()
                ts.append((time.perf_counter() - t0) * 1e3)
            used = sum(s.length for s in m.mgr.seqs.values())
            if rep >= 0:
                tr.write({"block_size": bs, "rep": rep, "step_ms": [round(x, 3) for x in ts], "used": used,
                          "wasted": m.mgr.wasted_slots(), "table_entries": sum(len(s.table) for s in m.mgr.seqs.values()), "gpu": (g := trace.gpu_state())})
                if float(g.get("temperature.gpu", 0)) >= 84: print("cooling pause", flush=True); time.sleep(45)
    tr.close(); rs = trace.load("results/engine/block_sweep.jsonl", timed=True)[1]
    for bs in SIZES:
        s = [r for r in rs if r["block_size"] == bs]; w = s[0]
        print(f"block {bs:4d}  median step {statistics.median(x for r in s for x in r['step_ms']):6.2f} ms  "
              f"waste {w['wasted'] / (w['wasted'] + w['used']):5.1%}  table entries {w['table_entries']}")


if __name__ == "__main__": main()
