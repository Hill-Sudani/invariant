"""Which adapters are on the GPU? Hundreds live in host RAM, a few in GPU slots. No torch here, so it can be tested alone.

    pinned     a running request uses it: must not be evicted
    evictable  on the GPU, nobody is using it: least recently used goes first
"""
from collections import OrderedDict


class AdapterPool:
    def __init__(self, num_slots, known, load):
        """known: names that can be served. load(name, slot): start the copy to the GPU."""
        self.known, self.load = known, load
        self.free, self.slot, self.pins = list(range(num_slots))[::-1], {}, {}
        self.idle = OrderedDict()                       # unpinned resident adapters, least recently used first
        self.stats = {"hits": 0, "misses": 0, "prefetches": 0, "evictions": 0}

    def _place(self, name, keep=()) -> bool:
        if self.free: s = self.free.pop()
        else:
            victim = next((n for n in self.idle if n not in keep), None)
            if victim is None: return False
            del self.idle[victim]; s = self.slot.pop(victim); self.stats["evictions"] += 1
        self.load(name, s); self.slot[name] = s; return True

    def acquire(self, name) -> bool:
        """Pin for one request, loading it first if needed. False: every slot is in use, try again later."""
        hit = name in self.slot
        if not hit and not self._place(name): return False
        self.stats["hits" if hit else "misses"] += 1
        self.idle.pop(name, None); self.pins[name] = self.pins.get(name, 0) + 1; return True

    def release(self, name):
        self.pins[name] -= 1
        if not self.pins[name]: del self.pins[name]; self.idle[name] = None         # newest end of the LRU order

    def prefetch(self, upcoming):
        """Load adapters of requests that are still queueing. Never pushes out one that an earlier request in the queue needs."""
        for i, name in enumerate(upcoming):
            if name not in self.slot:
                if not self._place(name, keep=set(upcoming[:i])): return
                self.stats["prefetches"] += 1; self.idle[name] = None

    def check(self):
        res = set(self.slot); assert res == set(self.pins) | set(self.idle) and not set(self.pins) & set(self.idle), "pinned and idle must split the residents"
        assert sorted([*self.slot.values(), *self.free]) == list(range(len(self.slot) + len(self.free))), "a slot is lost or used twice"
