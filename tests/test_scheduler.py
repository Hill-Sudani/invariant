"""The scheduler against a fake model that is honest about memory: it stores token ids in KV slots and
predicts from what it reads back. Lost, repeated, misplaced or overwritten tokens change its output."""
import random
import pytest
from invariant.kv import BlockManager
from invariant.scheduler import Engine, Request


def predict(seq): return hash(tuple(seq)) % 50000


class Row(list):
    def argmax(self, _): return self
    def tolist(self): return list(self)


class FakeModel:
    def __init__(self, blocks, bs): self.mgr = BlockManager(blocks, bs); self.mem = [None] * (blocks * bs); self.sizes = []
    def step(self, work):
        for sid, new in work:
            for s, t in zip(self.mgr.extend(sid, len(new)), new): self.mem[s] = t
        self.mgr.check(); self.sizes.append(sum(len(n) for _, n in work))
        return Row(predict([self.mem[s] for s in self.mgr.slots(sid, 0, self.mgr.seqs[sid].length)]) for sid, _ in work)


def truth(r):
    s = list(r.prompt)
    for _ in range(r.max_new): s.append(predict(s))
    return s[len(r.prompt):]


def simulate(seed, blocks, bs, n=60, cls=Engine, **kw):
    rng = random.Random(seed); eng = cls(FakeModel(blocks, bs), **kw); cap = blocks * bs
    todo = [Request(i, [rng.randrange(1000) for _ in range(rng.randint(1, cap // 2))], rng.randint(1, cap // 3)) for i in range(n)]
    reqs, step, order = list(todo), 0, []
    while todo or eng.busy():
        while todo and rng.random() < 0.4: eng.sched.submit(todo.pop(0))
        oldest = (eng.sched.running or [None])[0]; before = oldest and oldest.preempted
        for r, _ in eng.step(lambda: step):
            if len(r.out) == 1: order.append(r.rid)
        assert not oldest or oldest.preempted == before, "the oldest request lost its work"
        step += 1; assert step < 100000, "no progress"
    return eng, reqs, order


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("blocks,bs", [(6, 4), (16, 4), (12, 16), (200, 1)])
def test_every_request_gets_exactly_its_tokens(seed, blocks, bs):
    eng, reqs, order = simulate(seed, blocks, bs, max_running=8, max_tokens=32)
    for r in reqs: assert r.out == truth(r) and len(r.times) == r.max_new and r.times == sorted(r.times)
    assert len(eng.sched.mgr.free) == blocks, "blocks leaked"
    assert max(eng.model.sizes) <= 32, "token budget exceeded"


def test_the_tests_really_preempt():
    assert sum(simulate(s, 16, 4, max_running=8, max_tokens=32)[0].sched.preemptions for s in range(12)) > 50


def test_first_tokens_come_in_arrival_order():
    _, reqs, order = simulate(3, 400, 4, max_running=64, max_tokens=10**6); assert order == sorted(order)


def test_stop_token():
    r = Request(0, [1, 2, 3], 50); t = truth(r); r.stop = frozenset([t[4]]); e = Engine(FakeModel(50, 4)); e.sched.submit(r)
    while e.busy(): e.step(lambda: 0)
    assert r.out == t[:5] and r.finish_reason == "stop"


@pytest.mark.parametrize("prompt,new", [([], 5), ([1], 0), ([1] * 60, 10)])
def test_impossible_requests_are_refused(prompt, new):
    with pytest.raises(ValueError): Engine(FakeModel(16, 4)).sched.submit(Request(0, prompt, new))


# planted bugs: each must break the exact-output test
class KeepsStaleTokens(Engine):
    def __init__(self, *a, **k):
        super().__init__(*a, **k); s = self.sched; real = s._preempt
        def bad(r): real(r); r.out and r.out.pop()                      # forgets a token it already streamed
        s._preempt = bad
class CommitsHalfPrompts(Engine):
    def __init__(self, *a, **k): super().__init__(*a, **k); self.sched.pending_real = self.sched.pending; real = self.sched.commit
    def step(self, clock):
        w = self.sched.plan(); out = self.model.step([(r.rid, r.tokens[self.sched.cached(r):][:n]) for r, n in w]) if w else []
        new = []
        for (r, _), t in zip(w, out):                                   # treats a partly loaded prompt as finished
            r.out.append(t); r.times.append(0); new.append((r, t))
            if len(r.out) >= r.max_new: self.sched.mgr.release(r.rid); self.sched.running.remove(r)
        return new
class RecomputesFromPromptOnly(Engine):
    def step(self, clock):
        w = self.sched.plan()
        if not w: return []
        feed = [(r.rid, ((r.prompt * 9)[:len(r.tokens)] if r.preempted and self.sched.cached(r) == 0 else r.tokens)[self.sched.cached(r):][:n]) for r, n in w]
        return self.sched.commit(w, self.model.step(feed).tolist(), 0 if not callable(clock) else clock())


@pytest.mark.parametrize("bug", [KeepsStaleTokens, CommitsHalfPrompts, RecomputesFromPromptOnly])
def test_planted_bug_is_caught(bug):
    wrong = 0
    for seed in range(6):
        try: wrong += any(r.out != truth(r) or len(r.times) != r.max_new for r in simulate(seed, 16, 4, cls=bug, max_running=8, max_tokens=32)[1])
        except (AssertionError, KeyError, ValueError): wrong += 1
    assert wrong
