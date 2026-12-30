"""The paging model against simulation and simple cases."""
import random
from invariant.load import poisson_requests, zipf_adapters
from invariant.paging_model import distinct, predict, zipf
C = {"adapters": 256, "max_running": 64, "mean_new_tokens": 72, "step_ms": 40, "step_ms_per_request": 0.3, "prompt_ms": 15, "adapter_bytes": 17.6e6, "bytes_per_s": 5e9}


def test_distinct_matches_simulation():
    rng = random.Random(0)
    for s in (0.0, 1.0, 1.5):
        p = zipf(256, s); sim = sum(len(set(rng.choices(range(256), p, k=40))) for _ in range(2000)) / 2000; assert abs(sim - distinct(p, 40)) < 0.3


def test_limits():
    assert abs(sum(zipf(256, 1.0)) - 1) < 1e-9 and abs(distinct(zipf(256, 0), 1) - 1) < 1e-9
    cap = [predict(C, 6, k, 1.0)["capacity"] for k in (4, 8, 16, 28)]; assert cap == sorted(cap) and cap[0] < cap[-1]      # more slots never hurt
    assert predict(C, 6, 28, 1.5)["distinct_needed"] < predict(C, 6, 28, 0.0)["distinct_needed"]                            # skew needs fewer adapters


def test_adapter_choice_is_seeded_and_skewed():
    def pick(seed, s):
        r = poisson_requests([{"prompt_tokens": [1]}], 1, 3000, 0); zipf_adapters(r, [str(i) for i in range(256)], s, seed); return [x.adapter for x in r]
    a = pick(1, 1.0); assert a == pick(1, 1.0) != pick(2, 1.0); top = max(a.count(x) for x in set(a)); assert 0.12 < top / 3000 < 0.21
