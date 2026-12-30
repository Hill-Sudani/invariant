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


EOS = (151645, 151643)      # <|im_end|>, <|endoftext|>


def wilson(k, n, z=1.96) -> list:
    """95% interval for a share, in percent. Unlike the simple formula it stays sensible near 0 and 1."""
    p, d = k / n, 1 + z * z / n; mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * max(0.0, mid - half), 1), round(100 * min(1.0, mid + half), 1)]


def answer(tokens):
    """The tokens a user would see: up to and including the first end marker."""
    end = next((i + 1 for i, t in enumerate(tokens) if t in EOS), len(tokens)); return tokens[:end]


def divergence(alone, other) -> dict:
    """alone, other: {id: row with tokens and sha}. Compares every request in `other` with the same request alone.
    A logit vector only counts while the texts still agree: after that the inputs differ, so differing bits mean nothing."""
    changed = visible = vectors = same = touched = 0; first = []
    for i, b in other.items():
        a = alone[i]; d = next((k for k, (x, y) in enumerate(zip(a["tokens"], b["tokens"])) if x != y), None); upto = len(a["tokens"]) if d is None else d + 1
        eq = sum(x == y for x, y in zip(a["sha"][:upto], b["sha"][:upto])); vectors += upto; same += eq; touched += eq < upto
        changed += d is not None; visible += answer(a["tokens"]) != answer(b["tokens"])
        if d is not None: first.append(d)
    n = len(other)
    return {"n": n, "answers_changed": visible, "answers_changed_pct": round(100 * visible / n, 1), "ci95": wilson(visible, n), "texts64_changed": changed,
            "requests_with_any_logit_changed": touched, "vectors": vectors, "vectors_same_bits": same, "first_change_p50": pct(first, 50) if first else None}
