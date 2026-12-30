"""Engine tests on the real model in fp32, plus planted bugs that the same check must catch."""
import pytest, torch
import invariant.model as im
from invariant import trace
from scripts.check_engine import M, fragment, run
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
LIMIT = 0.01


@pytest.fixture(scope="module")
def m(): return im.Model(M, 400, dtype=torch.float32)


@pytest.fixture(scope="module")
def rows(): return sorted(trace.load("results/reference/fp32.jsonl")[1], key=lambda r: len(r["prompt_tokens"]))[20:23]


def replay(m, rows, chunk=10**9):
    """Logits for every token, feeding `chunk` tokens per step to all rows at once."""
    fragment(m); seq = {r["id"]: r["prompt_tokens"] + r["tokens"] for r in rows}; got = {i: [] for i in seq}; at = 0
    try:
        while any(at < len(s) for s in seq.values()):
            work = [(i, s[at:at + chunk]) for i, s in seq.items() if at < len(s)]; out = m.step(work, all_logits=True); o = 0
            for i, new in work: got[i].append(out[o:o + len(new)].cpu()); o += len(new)
            at += chunk
        m.mgr.check()
    finally:
        for i in list(m.mgr.seqs): m.mgr.release(i)
    return {i: torch.cat(v) for i, v in got.items()}


@pytest.fixture(scope="module")
def truth(m, rows):     # each request alone, whole sequence in one pass; checked against HF by scripts/check_engine.py
    return {r["id"]: replay(m, [r])[r["id"]] for r in rows}


def worst(a, b): return max(float((a[i] - b[i]).abs().max()) for i in b)


@pytest.mark.parametrize("chunk", [1, 7, 16, 33])
def test_chunked_and_batched_matches(m, rows, truth, chunk): assert worst(replay(m, rows, chunk), truth) < LIMIT


def test_greedy_matches_reference(m, rows):
    _, toks = run(m, rows, forced=False)
    for r in rows: assert toks[r["id"]] == r["tokens"]


def planted(monkeypatch, name):
    real = im.build_batch
    def bad(mgr, work, dev):
        b = real(mgr, work, dev)
        if name == "kv slot off by one": b.write = (b.write + 1) % (mgr.num_blocks * mgr.block_size)
        if name == "position off by one": b.pos = b.pos + (b.pos >= 16).long()
        if name == "mask lets one future token in": 
            for g in b.groups: g.mask = torch.cat([g.mask[..., :1], g.mask[..., :-1]], -1)
        if name == "wrong block-table entry":
            for g in b.groups:
                if g.read.shape[1] > 32: g.read[:, 16:32] = g.read[:, :16].clone()
        return b
    monkeypatch.setattr(im, "build_batch", bad)


@pytest.mark.parametrize("bug", ["kv slot off by one", "position off by one", "mask lets one future token in", "wrong block-table entry"])
def test_planted_bug_is_caught(m, rows, truth, monkeypatch, bug):
    planted(monkeypatch, bug); assert worst(replay(m, rows, 16), truth) > LIMIT


def test_forced_preemption_keeps_the_answers(m, rows):
    """Real model, cache too small for everyone: recomputed requests must still produce the reference text."""
    from invariant.kv import BlockManager
    from invariant.scheduler import Engine, Request
    old = m.mgr
    try:
        m.mgr = BlockManager(14, 16); e = Engine(m, max_tokens=64)
        reqs = [Request(r["id"], r["prompt_tokens"], 64) for r in rows]
        for r in reqs: e.sched.submit(r)
        while e.busy(): e.step(lambda: 0)
        assert e.sched.preemptions > 0, "the test did not force a preemption"
        for q, r in zip(reqs, rows): assert q.out == r["tokens"]
    finally: m.mgr = old
