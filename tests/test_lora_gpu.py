"""Mixed-adapter batches against merged weights, plus planted bugs. Tiny random adapters, real model, fp32."""
import json, shutil
import pytest, torch
from safetensors.torch import load_file, save_file
import invariant.lora as il
from invariant import trace
from invariant.model import Model
from scripts.check_engine import M
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
LIMIT, SCALE, N = 0.01, 2.0, 3


@pytest.fixture(scope="module")
def m():
    m = Model(M, 300, dtype=torch.float32, adapter_slots=N); g = torch.Generator().manual_seed(5)
    lay, n = il.layout(m.cfg, 16)
    for s in range(N):
        flat = torch.randn(n, generator=g)
        for (_, w), (at, shape) in lay.items(): flat[at:at + shape[0] * shape[1]] *= 0.02 if w == "A" else 0.01
        m.slots.load(s, flat, SCALE)
    return m


@pytest.fixture(scope="module")
def seqs(): return [r["prompt_tokens"][:20 + 5 * i] for i, r in enumerate(sorted(trace.load("results/reference/fp32.jsonl")[1], key=lambda r: -len(r["prompt_tokens"]))[:6])]
USE = [2, 0, None, 2, 1, 0]             # repeated, unsorted, and one request on the base model


@pytest.fixture(scope="module")
def truth(m, seqs):
    """The other way to compute it: add scale * B A into the weights, then run with no adapter path at all."""
    out = {}; keep = {k: m.w[k + ".weight"].clone() for k in m.slots.A}       # m.w holds views, so writing to them changes the model
    for s in {*USE}:
        for name, w in keep.items(): m.w[name + ".weight"].copy_(w)
        if s is not None:
            for name in m.slots.A: m.w[name + ".weight"] += SCALE * m.slots.B[name][s] @ m.slots.A[name][s]
        for i, u in enumerate(USE):
            if u == s: out[i] = m.step([(i, seqs[i])], all_logits=True); m.mgr.release(i)
    for name, w in keep.items(): m.w[name + ".weight"].copy_(w)
    return out


def replay(m, seqs, chunks):
    """All requests together, each fed in its own chunk size, so prompts and decodes share steps."""
    at, got = [0] * len(seqs), {i: [] for i in range(len(seqs))}
    try:
        while live := [i for i in range(len(seqs)) if at[i] < len(seqs[i])]:
            work = [(i, seqs[i][at[i]:at[i] + chunks[i]]) for i in live]; o = 0
            out = m.step(work, all_logits=True, slots=[USE[i] for i in live])
            for i, new in work: got[i].append(out[o:o + len(new)]); o += len(new); at[i] += len(new)
    finally:
        for i in list(m.mgr.seqs): m.mgr.release(i)
    return {i: torch.cat(v) for i, v in got.items()}


def worst(a, b): return max(float((a[i] - b[i]).abs().max()) for i in b)
MIX = [1, 1, 9, 1, 30, 1]


@pytest.mark.parametrize("chunks", [[99] * 6, [1] * 6, MIX])
def test_mixed_batch_matches_merged_weights(m, seqs, truth, chunks): assert worst(replay(m, seqs, chunks), truth) < LIMIT


def test_adapters_really_change_the_output(m, seqs, truth):
    base = m.step([(0, seqs[0])], all_logits=True); m.mgr.release(0); assert float((base - truth[0]).abs().max()) > 100 * LIMIT


@pytest.mark.parametrize("bug", ["neighbour's adapter", "scale left out", "rows swapped between requests", "tile drops its last row", "tile uses the next tile's slot"])
def test_planted_bug_is_caught(m, seqs, truth, monkeypatch, bug):
    real = il.LoraBatch.__init__
    def bad(self, pool, sizes, slots, device):
        if bug == "neighbour's adapter": slots = [None if s is None else (s + 1) % N for s in slots]
        real(self, pool, sizes, slots, device)
        perm, start, count, slot = self.tiles
        if bug == "rows swapped between requests": self.tiles[0] = perm.roll(1)
        if bug == "tile drops its last row": self.tiles[2] = count - (count > 1).int()
        if bug == "tile uses the next tile's slot": self.tiles[3] = slot.roll(1)
    monkeypatch.setattr(il.LoraBatch, "__init__", bad)
    if bug == "scale left out": monkeypatch.setattr(m.slots, "scale", torch.ones_like(m.slots.scale))
    assert worst(replay(m, seqs, MIX), truth) > LIMIT


def test_unknown_slot_is_refused(m):
    with pytest.raises(ValueError): il.LoraBatch(m.slots, [1], [N], "cuda")


# reading files: everything unsupported must be refused, never half-loaded
@pytest.fixture
def folder(tmp_path): return shutil.copytree("adapters/syn000", tmp_path / "a")


def test_reads_a_peft_folder(m, folder):
    flat, scale = il.read_adapter(folder, m.cfg, 16); t = load_file(folder / "adapter_model.safetensors"); at, shape = il.layout(m.cfg, 16)[0]["layers.7.mlp.up_proj", "B"]
    assert scale == 2 and torch.equal(flat[at:at + 4864 * 16].view(shape), t["base_model.model.model.layers.7.mlp.up_proj.lora_B.weight"])


@pytest.mark.parametrize("change", [{"r": 8}, {"use_dora": True}, {"use_rslora": True}, {"bias": "all"}, {"alpha_pattern": {"q_proj": 4}}])
def test_unsupported_config_is_refused(m, folder, change):
    p = folder / "adapter_config.json"; p.write_text(json.dumps(json.loads(p.read_text()) | change))
    with pytest.raises(ValueError): il.read_adapter(folder, m.cfg, 16)


@pytest.mark.parametrize("damage", ["missing B", "extra tensor", "wrong shape"])
def test_damaged_file_is_refused(m, folder, damage):
    p = folder / "adapter_model.safetensors"; t = load_file(p); k = "base_model.model.model.layers.0.mlp.up_proj.lora_B.weight"
    if damage == "missing B": del t[k]
    if damage == "extra tensor": t[k.replace("mlp.up_proj", "mlp.other_proj")] = t[k].clone()
    if damage == "wrong shape": t[k] = t[k][:, :8].clone()
    save_file(t, p)
    with pytest.raises(ValueError): il.read_adapter(folder, m.cfg, 16)
