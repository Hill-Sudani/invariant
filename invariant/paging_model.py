"""When does paging adapters hurt? A prediction from a few measured constants. Stdlib only, so verify.py can recompute it.

Two different costs:
  copying   every load takes adapter_bytes / bandwidth. It hurts if the PCIe link is busy a large share of the time.
  waiting   running requests pin their adapters. If they need more distinct adapters than there are slots, new requests queue
            although the GPU has room.
"""


def zipf(n, s):
    """Popularity of n adapters: the k-th most popular has weight 1 / k^s. s = 0 means all equal."""
    w = [k ** -s for k in range(1, n + 1)]; t = sum(w); return [x / t for x in w]


def distinct(p, L):
    """Expected number of different adapters among L independent requests."""
    return sum(1 - (1 - x) ** L for x in p)


def predict(c, rate, slots, s):
    """c: constants. Capacity = highest arrival rate at which the slots suffice, from Little's law: running = rate * time in system."""
    p = zipf(c["adapters"], s)
    def step(L): return (c["step_ms"] + c["step_ms_per_request"] * L) / 1e3
    def cap(L):         # arrival rate that keeps L requests running; each arrival also delays everyone by one prompt
        return 1 / (c["mean_new_tokens"] * step(L) / L + c["prompt_ms"] / 1e3)
    L = 1.0
    while L < c["max_running"] and distinct(p, L + 0.1) <= slots: L += 0.1
    most = min(L, c["max_running"]); capacity = cap(most)
    n = 1.0
    while n < c["max_running"] and cap(n) < rate: n += 0.1
    load_ms = c["adapter_bytes"] / c["bytes_per_s"] * 1e3
    return {"rate": rate, "slots": slots, "zipf": s, "running_needed": round(n, 1), "distinct_needed": round(distinct(p, n), 1), "capacity": round(capacity, 2),
            "queue_builds": capacity < rate, "load_ms": round(load_ms, 2), "link_busy_pct_at_most": round(100 * min(rate, capacity) * load_ms / 1e3, 1)}
