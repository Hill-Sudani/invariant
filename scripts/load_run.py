"""Night 3: base model under Poisson load. One trace per setting, one row per request plus step samples."""
import statistics, sys, time, torch
from invariant import trace
from invariant.load import drive, poisson_requests
from invariant.model import Model
from invariant.scheduler import Engine
from scripts.check_engine import M
SETTINGS = {"rate1": (1, 4000), "rate2": (2, 4000), "rate4": (4, 4000), "rate8": (8, 4000), "rate4_tight": (4, 160)}
N, SEED, KW = 120, 7, {"max_running": 64, "max_tokens": 1024}


def one(m, name, rate, blocks, prompts):
    from invariant.kv import BlockManager
    m.mgr = BlockManager(blocks, 16); e = Engine(m, **KW)
    reqs = poisson_requests(prompts, rate, N, SEED)
    tr = trace.Trace(f"results/load/{name}.jsonl", "load", {"rate": rate, "blocks": blocks, "n": N, "seed": SEED, **KW, "mode": "standard", "adapters": 0})
    steps = drive(e, reqs)
    for r in reqs:
        tr.write({"rid": r.rid, "arrival": r.arrival, "prompt": len(r.prompt), "max_new": r.max_new, "tokens": r.out,
                  "times": [round(t, 5) for t in r.times], "preempted": r.preempted, "finish": r.finish_reason})
    tr.write({"steps": steps, "preemptions": e.sched.preemptions, "free_at_end": len(e.sched.mgr.free)}); tr.close()
    ttft = sorted(r.times[0] - r.arrival for r in reqs); dur = max(r.times[-1] for r in reqs) - reqs[0].arrival
    print(f"{name:12s} TTFT p50 {ttft[N//2]*1e3:7.0f} ms  p99 {ttft[int(N*.99)]*1e3:7.0f} ms  {sum(len(r.out) for r in reqs)/dur:6.1f} tok/s  "
          f"step p50 {statistics.median(s[1] for s in steps)*1e3:5.1f} ms  max running {max(s[2] for s in steps)}  preempted {e.sched.preemptions}", flush=True)


def main():
    torch.cuda.set_per_process_memory_fraction(0.80)
    prompts = trace.load("results/reference/fp32.jsonl")[1]; m = Model(M, 4000)
    for _ in range(30): m.step([(-1, [1] * 8)])      # warm up clocks and allocator
    m.mgr.release(-1)
    for name, (rate, blocks) in SETTINGS.items():
        if len(sys.argv) < 2 or name in sys.argv[1:]: one(m, name, rate, blocks, prompts); time.sleep(20)


if __name__ == "__main__": main()
