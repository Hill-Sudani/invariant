"""Poisson load generator. Arrivals are fixed by the seed before the run and never wait for the server
(open loop), so a slow server builds a queue instead of quietly receiving less traffic."""
import random, time
from invariant.paging_model import zipf
from invariant.scheduler import Request


def poisson_requests(prompts, rate, n, seed, out_range=(16, 128)):
    rng, t, reqs = random.Random(seed), 0.0, []
    for i in range(n):
        t += rng.expovariate(rate); p = rng.choice(prompts)
        reqs.append(Request(i, p["prompt_tokens"], rng.randint(*out_range), arrival=t))
    return reqs


def zipf_adapters(reqs, names, s, seed):
    """Give each request an adapter, some far more popular than others. Which ones are popular is itself random."""
    rng = random.Random(f"adapters {seed}"); order = rng.sample(names, len(names))
    for r, a in zip(reqs, rng.choices(order, zipf(len(names), s), k=len(reqs))): r.adapter = a


def drive(engine, reqs, sleep=time.sleep):
    """Replay arrivals against the real clock. Returns per-step stats."""
    t0 = time.perf_counter(); clock = lambda: time.perf_counter() - t0; i, steps = 0, []
    while i < len(reqs) or engine.busy():
        while i < len(reqs) and reqs[i].arrival <= clock(): engine.sched.submit(reqs[i]); i += 1
        if not engine.busy(): sleep(max(0.0, reqs[i].arrival - clock())); continue
        s = clock(); engine.step(clock); s2 = engine.sched
        steps.append((round(s, 5), round(clock() - s, 5), len(s2.running), len(s2.waiting), len(s2.mgr.free)))
    return steps
