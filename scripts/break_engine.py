"""Night 11: does anyone notice when the engine is broken?   python scripts/break_engine.py

Each bug below is a change to the source text of a copy of the engine. Every copy then serves the same 18 requests with trained adapters:
  bits    alone, then all at once through a server that is too small (45 KV blocks, 3 adapter slots). Same logit bits?
  right   four prompts whose last 4 tokens come one at a time, in one batch. Logits close to the CLEAN engine in fp32?
A bug counts as caught if either check fails or the engine crashes. The untouched copy must pass both, or a "catch" would mean nothing.
"""
import json, os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
E, K, L, S, KV, P = (f"invariant/{f}.py" for f in ("exact", "kernels", "lora", "scheduler", "kv", "pool"))
LOOP, LAST = "for c0 in range(0, tl.max(p, axis=0) + 1, C):", "tl.max(p, axis=0)"
BUGS = {        # name: (what goes wrong, [(file, old text, new text)])
    "clean": ("nothing", []),
    "block_table": ("attention reads the next entry of the block table", [(E, "tab + c // BS", "tab + (c // BS + 1) % width")]),
    "kv_slot": ("KV written one place off", [(KV, "* b + p % b for", "* b + (p + 1) % b for")]),
    "adapter_row": ("LoRA's second half uses the adapter of the neighbouring tile", [(K, "on = i < tl.load(count + t); s = tl.load(slot + t); n = n0", "on = i < tl.load(count + t); s = tl.load(slot + (t + 1) % tiles); n = n0")]),
    "split_k": ("split-K for small batches: two partial sums, added at the end", [
        (E, "HAS_BIAS: tl.constexpr, BM", "HAS_BIAS: tl.constexpr, SPLIT: tl.constexpr, BM"), (E, "HAS_BIAS=b is not None, BM", "HAS_BIAS=b is not None, SPLIT=M <= 32, BM"),
        (E, "    acc = tl.zeros((BM, BN), dtype=tl.float32)\n", "    acc = tl.zeros((BM, BN), dtype=tl.float32); other = tl.zeros((BM, BN), dtype=tl.float32)\n"),
        (E, "        acc = tl.dot(a, c, acc, allow_tf32=False)\n", "        acc = tl.dot(a, c, acc, allow_tf32=False)\n        if SPLIT: acc, other = other, acc\n"), (E, "    if HAS_BIAS: acc +=", "    acc += other\n    if HAS_BIAS: acc +=")]),
    "stale_lru": ("an evicted adapter is still listed as resident", [(P, "s = self.slot.pop(victim)", "s = self.slot[victim]")]),
    "evict_in_use": ("an adapter in use can be evicted", [(P, "        self.idle.pop(name, None); self.pins", "        self.idle[name] = None; self.pins")]),
    "no_scale": ("LoRA scale forgotten", [(K, "(acc * tl.load(scale + s))", "acc")]),
    "position": ("after preemption every token sits one position too early", [(S, "self._leave(r); self.waiting.appendleft(r)", "self._leave(r); r.prompt = r.prompt[1:]; self.waiting.appendleft(r)")]),
    "chunk_edges": ("attention pieces counted back from the newest token", [(E, LOOP, f"for c0 in range(({LAST} + 1) % C - C, {LAST} + 1, C):"), (E, f"real = c <= {LAST}", f"real = (c >= 0) & (c <= {LAST})"), (E, "tl.where(c[None, :] <= p[:, None], s", "tl.where((c[None, :] >= 0) & (c[None, :] <= p[:, None]), s")]),
    "merge_order": ("attention pieces added last to first in big batches", [(E, LOOP, LOOP.replace("c0", "c1") + f"\n        c0 = tl.where(tiles > 4, {LAST} // C * C - c1, c1)")]),
    "future_token": ("each query also sees one later token", [(E, "c[None, :] <= p[:, None], s", "c[None, :] <= p[:, None] + 1, s")]),
}
NEW, BLOCKS = 40, 45         # chosen by simulating the scheduler: 3 preemptions. A first version had none, and the "position" bug went unnoticed


def requests():
    """Waves of three adapters: 3 + 3 + the first 3 again, so evicted adapters are needed again."""
    rows = [json.loads(l) for l in open("data/prompts512.jsonl")]; rows = [r for r in rows if r["adapter"] and 100 <= len(r["prompt_tokens"]) <= 260]; names = sorted({r["adapter"] for r in rows}); out = []
    for wave in (names[:3], names[3:6], names[:3]):
        for n in wave * 2: out.append(next(r for r in rows if r["adapter"] == n and r not in out))
    return out


def build(mode, dtype):
    import torch
    from invariant.exact import MODES
    from invariant.lora import HostStore
    from scripts.check_engine import M, fragment
    torch.cuda.set_per_process_memory_fraction(0.40 if mode == "invariant" else 0.8); names = sorted({r["adapter"] for r in requests()}); m = MODES[mode](M, 100 if dtype == "fp32" else BLOCKS, dtype=getattr(torch, "float32" if dtype == "fp32" else "float16"), adapter_slots=len(names))
    fragment(m); store = HostStore([f"adapters/{n}" for n in names], m.cfg); slot = {n: i for i, n in enumerate(names)}
    for n, i in slot.items(): m.slots.load(i, *store.get(n))
    return m, store, slot


def right(m, slot):
    """Four short prompts together, the last 4 tokens one at a time -> logits of those 5 steps"""
    import torch
    rs = sorted(requests(), key=lambda r: len(r["prompt_tokens"]))[:4]; use = [slot[r["adapter"]] for r in rs]; out = []
    for cut in (slice(0, -4), slice(-4, -3), slice(-3, -2), slice(-2, -1), slice(-1, None)): out.append(m.step([(i, r["prompt_tokens"][cut]) for i, r in enumerate(rs)], slots=use).cpu())
    for i in range(4): m.mgr.release(i)
    return torch.stack(out)


def worker(name, golden):
    import torch
    import scripts.divergence as d
    from invariant.pool import AdapterPool
    from scripts.check_engine import LIMITS
    d.NEW = NEW; res = {"bug": name, "max_abs": None, "vectors": 0, "differ": None, "crash": None}
    try:
        m, store, slot = build("invariant", "fp16"); e = float((right(m, slot) - torch.load(golden)).abs().max()); res["max_abs"] = round(e, 4) if e == e else "nan"
        rs = requests(); alone = {}
        for r in rs: alone |= d.lockstep(m, slot, [r])
        crowd, info = d.served(m, slot, rs, None, AdapterPool(3, store.index, lambda n, s: m.slots.load(s, *store.get(n))), max_tokens=200); res |= {"preemptions": info["preemptions"], "evictions": info["pool"]["evictions"], "batch_max": info["batch_max"]}
        res["vectors"] = len(rs) * NEW; res["differ"] = sum(a != b for r in rs for a, b in zip(alone[r["id"]][1], crowd[r["id"]][1], strict=True))
    except Exception as x: res["crash"] = f"{type(x).__name__}: {str(x)[:100]}"
    res["wrong"] = res["max_abs"] is not None and (res["max_abs"] == "nan" or res["max_abs"] > LIMITS["fp16_max_abs"]); print("RESULT " + json.dumps(res), flush=True)


def main():
    from invariant import trace
    from scripts.check_engine import LIMITS
    root = Path.cwd(); tmp = Path(tempfile.mkdtemp()); g = str(tmp / "golden.pt"); subprocess.run([sys.executable, __file__, "golden", g], check=True, stderr=subprocess.DEVNULL)
    def one(name):
        d = tmp / name; shutil.copytree(root / "invariant", d / "invariant", ignore=shutil.ignore_patterns("__pycache__"))
        for f, a, b in BUGS[name][1]: s = (d / f).read_text(encoding="utf8"); assert s.count(a) == 1, (name, a, s.count(a)); (d / f).write_text(s.replace(a, b), encoding="utf8")
        p = subprocess.run([sys.executable, __file__, "worker", name, g], env=os.environ | {"PYTHONPATH": f"{d}:{root}"}, capture_output=True, text=True); line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        r = json.loads(line[0][7:]) if line else {"bug": name, "crash": p.stderr[-300:], "wrong": False, "differ": None, "max_abs": None}; print(json.dumps(r), flush=True); return r
    with ThreadPoolExecutor(2) as ex: rows = list(ex.map(one, BUGS))            # two at a time fit on the GPU
    c = rows[0]; assert not c["wrong"] and c["differ"] == 0 and not c["crash"] and c["preemptions"] and c["evictions"], f"the clean engine must pass while really preempting and evicting: {c}"
    tr = trace.Trace("results/engine/bugs.jsonl", "injected_bugs", {"limits": LIMITS, "new_tokens": NEW, "bugs": {k: v[0] for k, v in BUGS.items()}})
    for r in rows: tr.write(r)
    tr.close(); shutil.rmtree(tmp)


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]: worker(*sys.argv[2:])
    elif sys.argv[1:2] == ["golden"]:
        import torch
        m, _, slot = build("standard", "fp32"); torch.save(right(m, slot), sys.argv[2])
    else: main()
