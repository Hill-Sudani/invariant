"""One definition of each metric, used by run scripts and by verify.py. Stdlib only."""
import math


def pct(xs, p):
    """Nearest-rank percentile: always a value that was really observed."""
    s = sorted(xs); return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def summarize(rows) -> dict:
    """rows: requests with arrival and one timestamp per token. Times in ms.
    TTFT counts from the scheduled arrival, so time spent queueing is included.
    TPOT is per request: mean gap between its tokens after the first."""
    ttft = [(r["times"][0] - r["arrival"]) * 1e3 for r in rows]
    tpot = [(r["times"][-1] - r["times"][0]) / (len(r["times"]) - 1) * 1e3 for r in rows if len(r["times"]) > 1]
    dur = max(r["times"][-1] for r in rows) - min(r["arrival"] for r in rows)
    return {"n": len(rows), "ttft_p50": round(pct(ttft, 50), 1), "ttft_p99": round(pct(ttft, 99), 1), "tpot_p50": round(pct(tpot, 50), 1),
            "tpot_p99": round(pct(tpot, 99), 1), "tok_s": round(sum(len(r["times"]) for r in rows) / dur, 1)}
