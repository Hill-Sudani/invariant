"""Continuous batching: decide, before every step, which requests run and how many tokens each feeds.

One idea carries the whole file. A request is a list of tokens (prompt + generated so far) and the KV
cache holds a prefix of it. Every step feeds some of the tokens that are not cached yet:
    prefill   = many uncached tokens
    decode    = exactly one uncached token (the one just generated)
    recompute = a preempted request, back to zero cached tokens
There is no separate recovery path, so there is no recovery path to get wrong.
"""
from collections import deque
from dataclasses import dataclass, field
from itertools import islice
from invariant.kv import BlockManager


@dataclass(eq=False)
class Request:
    rid: int
    prompt: list
    max_new: int
    arrival: float = 0.0                    # when the user sent it, not when the engine noticed
    adapter: str | None = None              # None = base model
    stop: frozenset = frozenset()
    out: list = field(default_factory=list)
    times: list = field(default_factory=list)   # one timestamp per generated token
    preempted: int = 0
    finish_reason: str | None = None

    @property
    def tokens(self): return self.prompt + self.out


class Scheduler:
    def __init__(self, mgr: BlockManager, max_running=64, max_tokens=1024, max_len=4096, pool=None, lookahead=4):
        self.mgr, self.max_running, self.max_tokens, self.max_len = mgr, max_running, max_tokens, max_len
        self.pool, self.lookahead = pool, lookahead     # adapters; a request holds a pin exactly while it is in running
        self.waiting, self.running = deque(), []        # running stays in admission order: oldest first
        self.preemptions = 0

    def submit(self, r: Request):
        total = len(r.prompt) + r.max_new
        if not r.prompt or r.max_new < 1: raise ValueError("empty request")
        # a request that cannot fit alone would be preempted forever, so refuse it now
        if total > self.max_len or -(-(total - 1) // self.mgr.block_size) > self.mgr.num_blocks:
            raise ValueError(f"request needs {total} tokens, more than this server can hold")
        if r.adapter is not None and (self.pool is None or r.adapter not in self.pool.known): raise ValueError(f"unknown adapter {r.adapter!r}")
        self.waiting.append(r)

    def cached(self, r): return self.mgr.seqs[r.rid].length if r.rid in self.mgr.seqs else 0
    def pending(self, r): return len(r.prompt) + len(r.out) - self.cached(r)

    def _leave(self, r):
        """r stops running for any reason: give back its KV blocks and its adapter pin."""
        if r.rid in self.mgr.seqs: self.mgr.release(r.rid)
        self.running.remove(r)
        if r.adapter is not None: self.pool.release(r.adapter)

    def _preempt(self, r):
        """Drop its KV and requeue it at the front. Generated tokens are kept, so the user never sees a rewind."""
        self._leave(r); self.waiting.appendleft(r); r.preempted += 1; self.preemptions += 1

    def abort(self, rid) -> bool:
        """The client went away: free its memory now instead of finishing an answer nobody reads."""
        for r in [*self.waiting, *self.running]:
            if r.rid == rid:
                r.finish_reason = "abort"
                if r in self.running: self._leave(r)
                else: self.waiting.remove(r)
                return True
        return False

    def plan(self) -> list:
        """-> [(request, n_tokens)] whose blocks are guaranteed to be available."""
        budget, work, taken, preempted = self.max_tokens, [], 0, False
        free = lambda: len(self.mgr.free) - taken
        # 1. Decodes first, oldest first: a stream that has started should not stall behind new prompts.
        for r in list(self.running):
            if r not in self.running or self.pending(r) != 1 or budget == 0: continue
            need = self.mgr.blocks_needed(r.rid, 1)
            while need > free():
                victim = self.running[-1]           # newest: least work lost, and the oldest always advances
                self._preempt(victim); preempted = True
                if victim is r: break
            else:
                work.append((r, 1)); taken += need; budget -= 1
        # 2. Prompts already started continue in chunks, using whatever budget and blocks are left.
        promised = 0
        for r in self.running:
            left = self.pending(r)
            if left == 1: continue
            full = self.mgr.blocks_needed(r.rid, left)
            spare = -self.cached(r) % self.mgr.block_size
            n = min(left, budget, spare + free() * self.mgr.block_size)
            if n > 0: work.append((r, n)); need = self.mgr.blocks_needed(r.rid, n); taken += need; budget -= n; full -= need
            promised += full
        # 3. Admit new requests in arrival order, only if the whole prompt fits next to what is promised.
        #    One spare block per running request avoids admitting someone just to preempt them.
        while self.waiting and budget > 0 and not preempted and len(self.running) < self.max_running:
            r = self.waiting[0]; need = self.mgr.blocks_needed(r.rid, len(r.tokens))
            if need > free() - promised - len(self.running): break
            if r.adapter is not None and not self.pool.acquire(r.adapter): break    # every slot is in use by running requests
            self.waiting.popleft(); self.running.append(r)
            n = min(len(r.tokens), budget); now = self.mgr.blocks_needed(r.rid, n)
            work.append((r, n)); taken += now; budget -= n; promised += need - now
        if not work and self.running:               # half-loaded prompts blocking each other: free the newest
            self._preempt(self.running[-1]); return self.plan()
        if self.pool:                               # start copying what the queue needs next, while the GPU computes this step
            self.pool.prefetch(list(dict.fromkeys(r.adapter for r in islice(self.waiting, self.lookahead) if r.adapter is not None)))
        return work

    def commit(self, work, next_tokens, now) -> list:
        """Record results. Only a request whose tokens are all cached has produced a real next token."""
        new = []
        for (r, _), t in zip(work, next_tokens):
            if self.pending(r) > 0: continue
            r.out.append(t); r.times.append(now); new.append((r, t))
            if t in r.stop or len(r.out) == r.max_new:
                r.finish_reason = "stop" if t in r.stop else "length"
                self._leave(r)
        return new


class Engine:
    """Owns the model and the scheduler. One thread calls step()."""
    def __init__(self, model, **kw): self.model, self.sched = model, Scheduler(model.mgr, **kw)
    def busy(self): return bool(self.sched.waiting or self.sched.running)

    def step(self, clock) -> list:
        work = self.sched.plan()
        if not work: return []
        feed, pool = [(r.rid, r.tokens[self.sched.cached(r):][:n]) for r, n in work], self.sched.pool
        logits = self.model.step(feed, slots=[pool.slot.get(r.adapter) for r, _ in work]) if pool else self.model.step(feed)
        return self.sched.commit(work, logits.argmax(-1).tolist(), clock())     # .tolist() waits for the GPU, so the time is real
