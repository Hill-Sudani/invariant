"""Invariant mode on the real model: right answers (fp32, against the standard engine) and identical bits (fp16)."""
import random
import pytest, torch
from invariant import exact, trace
from invariant.exact import ExactModel, PagedModel
from invariant.model import Model
from scripts.check_engine import M, fragment
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.fixture(scope="module")
def seqs():
    rows = sorted(trace.load("results/reference/fp32.jsonl")[1], key=lambda r: len(r["prompt_tokens"])); return [rows[i]["prompt_tokens"] + rows[i]["tokens"] for i in (2, 20, 30, 40, 45, 58)]
USE = [2, 0, None, 1, 2, 0]


def fill(m):
    g = torch.Generator().manual_seed(5)
    for n in m.slots.A:
        m.slots.A[n].copy_(torch.randn(m.slots.A[n].shape, generator=g) * 0.02); m.slots.B[n].copy_(torch.randn(m.slots.B[n].shape, generator=g) * 0.01)
    m.slots.scale.fill_(2); return m


def replay(m, seqs, ids, chunk, seed=0, all_logits=True):
    """Logits of every position. chunk(i, at) = tokens request i feeds next; requests join a step in random order."""
    rng = random.Random(seed); fragment(m, seed); at = {i: 0 for i in ids}; got = {i: [] for i in ids}
    try:
        while live := [i for i in ids if at[i] < len(seqs[i])]:
            rng.shuffle(live); work = [(i, seqs[i][at[i]:at[i] + chunk(i, at[i])]) for i in live]; out = m.step(work, all_logits=True, slots=[USE[i] for i in live]); o = 0
            for i, new in work: got[i].append(out[o:o + len(new)].cpu()); o += len(new); at[i] += len(new)
    finally:
        for i in list(m.mgr.seqs): m.mgr.release(i)
    return {i: torch.cat(v) for i, v in got.items()}


def test_correct_in_fp32(seqs):
    short = [s[:90] for s in seqs]; a = fill(Model(M, 300, dtype=torch.float32, adapter_slots=3)); want = replay(a, short, range(6), lambda i, at: 999); del a; torch.cuda.empty_cache()
    b = fill(ExactModel(M, 300, dtype=torch.float32, adapter_slots=3))
    for chunk in (lambda i, at: 999, lambda i, at: 60 if at == 0 else 1):
        got = replay(b, short, range(6), chunk); assert max(float((got[i] - want[i]).abs().max()) for i in want) < 0.01


@pytest.fixture(scope="module")
def m(): torch.cuda.empty_cache(); return fill(ExactModel(M, 600, adapter_slots=3))


@pytest.fixture(scope="module")
def alone(m, seqs): return {i: replay(m, seqs, [i], lambda i, at: 999)[i] for i in range(6)}


def same(a, b): return all(torch.equal(a[i].view(torch.int32), b[i].view(torch.int32)) for i in b)


HISTORY = {"all prompts together": lambda i, at: 999, "chunks of 7": lambda i, at: 7, "chunks of 16": lambda i, at: 16, "chunks of 65": lambda i, at: 65,
           "prompt then one by one": lambda i, at: 40 if at == 0 else 1, "every request differently": lambda i, at: [1, 3, 17, 64, 100, 31][i]}


@pytest.mark.parametrize("name", HISTORY)
def test_same_bits_whatever_the_batch_and_history(m, seqs, alone, name): assert same(replay(m, seqs, range(6), HISTORY[name], seed=len(name)), alone)


@pytest.mark.parametrize("kind", [Model, PagedModel])
def test_other_modes_would_fail_this(seqs, kind):
    s = fill(kind(M, 600, adapter_slots=3)); a = {i: replay(s, seqs, [i], lambda i, at: 999)[i] for i in range(3)}; assert not same(replay(s, seqs, range(3), HISTORY["prompt then one by one"]), a)
