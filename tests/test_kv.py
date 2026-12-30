import random
import pytest
from invariant.kv import BlockManager, OutOfBlocks


def test_slots_follow_the_table():
    m = BlockManager(8, 4); m.extend(1, 3); m.extend(2, 5); s = m.extend(1, 3)   # request 1 is now split around request 2
    assert m.seqs[1].table == [0, 3] and s == [3, 12, 13]


def test_failed_extend_changes_nothing():
    m = BlockManager(2, 4); m.extend(1, 4)
    with pytest.raises(OutOfBlocks): m.extend(2, 5)
    assert 2 not in m.seqs and len(m.free) == 1; m.check()


@pytest.mark.parametrize("bs", [1, 8, 16, 64])
def test_random_traffic_against_a_simple_model(bs):
    rng, m, truth = random.Random(bs), BlockManager(40, bs), {}
    for i in range(4000):
        if truth and rng.random() < 0.15:
            sid = rng.choice(list(truth)); m.release(sid); del truth[sid]
        else:
            sid, n = rng.randrange(12), rng.randint(1, 3 * bs)
            try: truth.setdefault(sid, []).extend(m.extend(sid, n))
            except OutOfBlocks:
                if not truth[sid]: del truth[sid]
        m.check()
        flat = [s for v in truth.values() for s in v]
        assert len(flat) == len(set(flat)), "two tokens share a slot"
        for sid, v in truth.items(): assert m.slots(sid, 0, len(v)) == v, "a token moved"
        assert m.wasted_slots() < max(1, len(truth) * bs)
