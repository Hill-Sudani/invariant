"""Paged KV cache bookkeeping. Pure Python: no GPU, so it can be tested exhaustively.

Same idea as virtual memory. A request sees positions 0, 1, 2, ... (virtual). Its block table maps
each group of `block_size` positions to a physical block anywhere in the cache.

    physical slot of position p  =  table[p // block_size] * block_size  +  p % block_size
"""
from dataclasses import dataclass, field


class OutOfBlocks(Exception):
    """Not an error: the scheduler answers it by preempting someone."""


@dataclass
class Sequence:
    sid: int
    table: list = field(default_factory=list)   # physical block ids, in position order
    length: int = 0                             # tokens whose KV is stored


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks, self.block_size = num_blocks, block_size
        self.free = list(range(num_blocks - 1, -1, -1))     # stack: reuse the most recently freed block
        self.seqs: dict[int, Sequence] = {}

    def blocks_needed(self, sid: int, n_new: int) -> int:
        s = self.seqs.get(sid) or Sequence(sid)
        return -(-(s.length + n_new) // self.block_size) - len(s.table)

    def extend(self, sid: int, n_new: int) -> list[int]:
        """Reserve room for n_new tokens; return their physical slots. All or nothing."""
        need = self.blocks_needed(sid, n_new)
        if need > len(self.free):
            raise OutOfBlocks(f"need {need}, have {len(self.free)}")
        s = self.seqs.setdefault(sid, Sequence(sid))
        s.table += [self.free.pop() for _ in range(need)]
        start, s.length = s.length, s.length + n_new
        return self.slots(sid, start, s.length)

    def slots(self, sid: int, start: int, end: int) -> list[int]:
        t, b = self.seqs[sid].table, self.block_size
        return [t[p // b] * b + p % b for p in range(start, end)]

    def release(self, sid: int) -> None:
        self.free += reversed(self.seqs.pop(sid).table)

    def wasted_slots(self) -> int:
        """Reserved but unused: internal fragmentation, always under one block per sequence."""
        return sum(len(s.table) * self.block_size - s.length for s in self.seqs.values())

    def check(self) -> None:
        used = [b for s in self.seqs.values() for b in s.table]
        assert len(used) == len(set(used)), "a block belongs to two sequences"
        assert not set(used) & set(self.free), "a block is both used and free"
        assert len(used) + len(self.free) == self.num_blocks, "a block leaked"
        for s in self.seqs.values():
            assert len(s.table) == -(-s.length // self.block_size), "table size does not match length"
