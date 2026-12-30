"""Adapter paging without a GPU. The fake model holds a real slot array, so a stale or stolen slot changes the output."""
import random
import pytest
from invariant.pool import AdapterPool
from invariant.scheduler import Engine, Request
from tests.test_scheduler import FakeModel, Row, predict
NAMES = [f"a{i}" for i in range(12)]


class LoraModel(FakeModel):
    """Output depends on what is really in the slot. Copies land only when the step that needs them starts."""
    def __init__(self, blocks, bs, slots): super().__init__(blocks, bs); self.slots = [None] * slots; self.most = 0
    def load(self, name, s): self.slots[s] = name
    def step(self, work, slots):
        self.most = max(self.most, len({s for s in slots if s is not None}))
        super().step(work)
        return Row(predict([self.slots[s] if s is not None else "base"] + [self.mem[x] for x in self.mgr.slots(sid, 0, self.mgr.seqs[sid].length)]) for (sid, _), s in zip(work, slots))


def truth(r):
    s = list(r.prompt)
    for _ in range(r.max_new): s.append(predict([r.adapter or "base"] + s))
    return s[len(r.prompt):]


def simulate(seed, slots, blocks=40, n=50, pool_cls=AdapterPool, abort=False):
    rng = random.Random(seed); m = LoraModel(blocks, 4, slots); pool = pool_cls(slots, NAMES, m.load); e = Engine(m, pool=pool, max_running=8, max_tokens=32)
    todo = reqs = [Request(i, [rng.randrange(1000) for _ in range(rng.randint(1, 40))], rng.randint(1, 30), adapter=rng.choice([None] + NAMES[:3] * 4 + NAMES)) for i in range(n)]
    todo = list(reqs); step = 0
    while todo or e.busy():
        while todo and rng.random() < 0.4: e.sched.submit(todo.pop(0))
        if abort and rng.random() < 0.1 and e.busy(): e.sched.abort(rng.choice([*e.sched.running, *e.sched.waiting]).rid)
        e.step(lambda: 0); pool.check(); step += 1; assert step < 20000, "no progress"
        want = {}
        for r in e.sched.running:
            if r.adapter: want[r.adapter] = want.get(r.adapter, 0) + 1
        assert want == pool.pins, "a pin was lost or left behind"
    assert not pool.pins and len(m.mgr.free) == blocks
    return reqs, pool, e


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("slots", [1, 2, 5, 12])
def test_each_request_gets_its_own_adapter(seed, slots):
    reqs, pool, e = simulate(seed, slots)
    for r in reqs: assert r.out == truth(r)
    assert pool.stats["hits"] + pool.stats["misses"] >= sum(r.adapter is not None for r in reqs) and e.model.most <= slots


@pytest.mark.parametrize("seed", range(6))
def test_aborts_give_back_their_pins(seed):
    for r in simulate(seed, 3, abort=True)[0]: assert r.out == truth(r)[:len(r.out)]


def test_the_tests_really_page_and_preempt():
    runs = [simulate(s, 3) for s in range(10)]
    assert sum(p.stats["evictions"] for _, p, _ in runs) > 50 and sum(p.stats["prefetches"] for _, p, _ in runs) > 10 and sum(e.sched.preemptions for *_, e in runs) > 5


def test_least_recently_used_goes_first():
    log = []; p = AdapterPool(2, NAMES, lambda n, s: log.append((n, s)))
    for n in ("a0", "a1"): p.acquire(n); p.release(n)
    p.acquire("a0"); p.release("a0"); p.acquire("a2"); assert "a1" not in p.slot and "a0" in p.slot and log == [("a0", 0), ("a1", 1), ("a2", 1)]


def test_pinned_is_never_evicted():
    p = AdapterPool(1, NAMES, lambda n, s: None); assert p.acquire("a0") and not p.acquire("a1"); p.prefetch(["a1"]); assert "a0" in p.slot


def test_prefetch_does_not_push_out_what_the_queue_needs_sooner():
    p = AdapterPool(1, NAMES, lambda n, s: None); p.prefetch(["a0", "a1"]); assert list(p.slot) == ["a0"]


def test_unknown_adapter_is_refused():
    with pytest.raises(ValueError): Engine(LoraModel(20, 4, 2), pool=AdapterPool(2, NAMES, print)).sched.submit(Request(0, [1], 2, adapter="zzz"))
    with pytest.raises(ValueError): Engine(FakeModel(20, 4)).sched.submit(Request(0, [1], 2, adapter="a0"))


# planted bugs
class EvictsInUse(AdapterPool):
    def _place(self, name, keep=()):
        if not self.free and not self.idle and self.pins:
            v = next(iter(self.pins)); s = self.slot.pop(v); self.load(name, s); self.slot[name] = s; return True
        return super()._place(name, keep)
class StaleEntry(AdapterPool):                      # forgets that the evicted adapter is gone
    def _place(self, name, keep=()):
        old = dict(self.slot); ok = super()._place(name, keep)
        for k, v in old.items(): self.slot.setdefault(k, v)
        return ok
    def check(self): pass
class ForgetsToLoad(AdapterPool):
    def _place(self, name, keep=()):
        if self.stats["evictions"] < 3: return super()._place(name, keep)
        real, self.load = self.load, lambda n, s: None
        try: return super()._place(name, keep)
        finally: self.load = real


@pytest.mark.parametrize("bug", [EvictsInUse, StaleEntry, ForgetsToLoad])
def test_planted_bug_is_caught(bug):
    def broken(seed):
        try: return any(r.out != truth(r) for r in simulate(seed, 2, pool_cls=bug)[0])
        except (AssertionError, KeyError): return True
    assert any(broken(s) for s in range(4))
