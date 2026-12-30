"""Recompute every published number from raw traces. Exit code 0 only if all checks pass.

    python verify.py           # stdlib only, seconds, no GPU needed
    python verify.py --live    # also re-runs part of the fp32 reference on the GPU and compares bits

Checks whose data does not exist yet print PENDING and are never counted as passes.
"""
import json, statistics, sys
from pathlib import Path
from invariant import trace
from invariant.load import poisson_requests
from invariant.paging_model import predict
from invariant.stats import divergence, pct, summarize

R = trace.ROOT / "results"
CLAIMS = R / "claims.json"      # the numbers README/PRD quote; each must equal what is recomputed here
CHECKS = []


def check(f): CHECKS.append(f); return f
class Pending(Exception): pass


def need(cond, msg):
    if not cond: raise AssertionError(msg)


@check
def manifest():
    """every file in the manifest has the recorded SHA-256, and every trace is in the manifest"""
    m = json.loads(trace.MANIFEST.read_text())
    for rel, want in m.items():
        need((trace.ROOT / rel).exists(), f"{rel} is missing")
        need(trace.sha256_file(trace.ROOT / rel) == want, f"{rel} does not match its recorded hash")
    for p in R.rglob("*.jsonl"):
        need(p.relative_to(trace.ROOT).as_posix() in m, f"{p.name} is not registered")
    return f"{len(m)} files"


@check
def reference():
    """fp32 reference is complete and self-consistent"""
    h, rows = trace.load(R / "reference/fp32.jsonl"); n = h["config"]["new_tokens"]
    need([r["id"] for r in rows] == list(range(64)), "expected prompts 0..63 in order")
    for r in rows:
        need(len(r["tokens"]) == len(r["margins"]) == len(r["logit_sha"]) == n, f"prompt {r['id']} has the wrong length")
        need(min(r["margins"]) >= 0, "negative top-1 margin")
    return f"{len(rows)} prompts x {n} tokens"


@check
def precision():
    """fp16/bf16 agreement with fp32, recomputed from per-prompt rows"""
    _, rows = trace.load(R / "reference/precision.jsonl"); c = json.loads(CLAIMS.read_text())["precision"]; out = []
    for d in ("fp16", "bf16"):
        s = [r for r in rows if r["dtype"] == d]
        got = {"agree": sum(r["argmax_agree"] for r in s), "positions": sum(r["positions"] for r in s),
               "nonfinite": sum(r["nonfinite_positions"] for r in s)}
        need(got == c[d], f"{d}: claimed {c[d]}, recomputed {got}"); out.append(f"{d} {got['agree']}/{got['positions']}")
    return ", ".join(out)


@check
def kernel_probe():
    """stock matmul varies with batch size, the fixed-tile kernel does not (probe data, not the engine)"""
    rows = json.loads((R / "probes/gemm_invariance.json").read_text())["rows"]
    c = json.loads(CLAIMS.read_text())["gemm_probe"]; got = {}
    for impl in ("torch", "triton_fixed"):
        s = [r for r in rows if r["impl"] == impl]
        for r in s: need(sum(r["mismatch_by_M"].values()) == r["mismatch"], f"{r['shape']}: totals disagree")
        got[impl] = [sum(r["mismatch"] for r in s), sum(r["total"] for r in s)]
    need(got == c, f"claimed {c}, recomputed {got}"); need(got["triton_fixed"][0] == 0, "fixed-tile kernel is not invariant")
    return f"torch {got['torch'][0]}/{got['torch'][1]}, fixed {got['triton_fixed'][0]}/{got['triton_fixed'][1]}"


@check
def engine_correctness():
    """our engine matches Hugging Face fp32 within limits fixed in advance; token changes only at near-ties"""
    if "results/engine/correctness.jsonl" not in json.loads(trace.MANIFEST.read_text()): raise Pending
    h, rows = trace.load(R / "engine/correctness.jsonl"); lim, out = h["config"]["limits"], []
    for name, cap in (("fp32_alone", lim["fp32_max_abs"]), ("fp16_alone", lim["fp16_max_abs"]), ("fp16_batch64", lim["fp16_max_abs"])):
        s = [r for r in rows if r["config"] == name]
        need([r["id"] for r in s] == list(range(64)), f"{name}: expected prompts 0..63")
        worst = max(r["max_abs"] for r in s); need(worst <= cap, f"{name}: max |d| {worst:.4f} over the limit {cap}")
        for r in s:
            need(r["first_divergence"] is None or r["ref_margin_there"] <= lim["near_tie_margin"],
                 f"{name} prompt {r['id']}: token changed at margin {r['ref_margin_there']}, not a near-tie")
        out.append(f"{name} {worst:.2g}")
    return "max|d|: " + ", ".join(out)


@check
def invariant_correctness():
    """invariant mode is also RIGHT, not only repeatable: same limits against Hugging Face fp32"""
    if not (R / "engine/correctness_exact.jsonl").exists(): raise Pending
    h, rows = trace.load(R / "engine/correctness_exact.jsonl"); lim, got = h["config"]["limits"], {}
    for name, cap in (("fp32_batch16", lim["fp32_max_abs"]), ("fp16_batch64", lim["fp16_max_abs"])):
        s = [r for r in rows if r["config"] == name]; need(sorted(r["id"] for r in s) == list(range(64)), f"{name}: expected prompts 0..63"); got[name] = round(max(r["max_abs"] for r in s), 5)
        need(got[name] <= cap, f"{name}: over the limit"); need(all(r["first_divergence"] is None or r["ref_margin_there"] <= lim["near_tie_margin"] for r in s), f"{name}: a token changed away from a near-tie")
    need(got == json.loads(CLAIMS.read_text()).get("correctness_exact"), "claims differ from traces"); return f"max|d|: {got}"


def _night2():
    c = [r for r in trace.load(R / "engine/correctness.jsonl")[1] if r["config"] == "fp16_batch64"]
    b = trace.load(R / "engine/block_sweep.jsonl", timed=True)[1]; sweep = {}
    for bs in sorted({r["block_size"] for r in b}):
        s = [r for r in b if r["block_size"] == bs]
        sweep[str(bs)] = {"median_ms": round(statistics.median(x for r in s for x in r["step_ms"]), 1),
                          "waste_pct": round(100 * s[0]["wasted"] / (s[0]["wasted"] + s[0]["used"]), 1)}
    return {"preview": {"logits_same_bits": sum(r["bits_equal_to_alone"] for r in c), "logits": sum(r["positions"] for r in c),
                        "texts_changed": sum(not r["text_equal_to_alone"] for r in c), "texts": len(c)}, "block_sweep": sweep}


@check
def night2_numbers():
    """standard-mode divergence preview and KV block sweep match the claims; the timed run did not swap"""
    got, c = _night2(), json.loads(CLAIMS.read_text())
    for k, v in got.items(): need(c.get(k) == v, f"{k}: claimed {c.get(k)}, recomputed {v}")
    p = got["preview"]; return f"alone vs batch of 64: {p['logits_same_bits']}/{p['logits']} logits same bits, {p['texts_changed']}/{p['texts']} texts changed"


def _adapters(file="adapters"):
    h, rows = trace.load(R / f"engine/{file}.jsonl"); c, ref = h["config"], {r["id"]: r for r in rows if r["config"] == "reference"}; out = {}
    need(len(ref) == 36 and len({r["adapter"] for r in ref.values()}) == 9, "expected 36 requests over 8 adapters and the base model")
    for name, cap in (("fp32_alone", "fp32_max_abs"), ("fp32_mixed", "fp32_max_abs"), ("fp16_mixed", "fp16_max_abs")):
        s = [r for r in rows if r["config"] == name]; need(sorted(r["id"] for r in s) == sorted(ref), f"{name}: requests missing")
        for r in s:
            need(r["max_abs"] <= c["limits"][cap], f"{name} request {r['id']}: max |d| {r['max_abs']:.4f} over the limit")
            need(r["agree"] + len(r["margins_where_different"]) == c["new_tokens"], f"{name} request {r['id']}: tokens do not add up")
            need(max(r["margins_where_different"], default=0) <= c["limits"]["near_tie_margin"], f"{name} request {r['id']}: token changed away from a near-tie")
        out[name] = {"max_abs": round(max(r["max_abs"] for r in s), 5), "agree": sum(r["agree"] for r in s), "positions": len(s) * c["new_tokens"]}
    s = [r for r in ref.values() if r["adapter"]]; out["texts_changed_by_adapter"] = [sum(r["changed_vs_base"] for r in s), len(s)]
    return out


@check
def adapters_vs_merged():
    """a batch mixing 8 synthetic adapters and the base model matches weights merged by PEFT in fp32"""
    got, c = _adapters(), json.loads(CLAIMS.read_text()).get("adapters"); need(got == c, f"claimed {c}, recomputed {got}")
    need(got["texts_changed_by_adapter"][0] > 0, "the adapters changed nothing, so this check proves nothing")
    return "max|d|: " + ", ".join(f"{k} {v['max_abs']:.2g}" for k, v in got.items() if "_" in k and isinstance(v, dict))


@check
def real_adapters_vs_merged():
    """the same for the 8 trained adapters, which are the very files that were scored on held-out data"""
    if not (R / "engine/adapters_real.jsonl").exists(): raise Pending
    got, c = _adapters("adapters_real"), json.loads(CLAIMS.read_text()).get("adapters_real"); need(got == c, f"claimed {c}, recomputed {got}")
    a, b = (trace.load(R / f)[0]["config"]["adapter_sha"] for f in ("engine/adapters_real.jsonl", "adapters/heldout.jsonl")); need(a == b, "different adapter files were scored and compared")
    return "max|d|: " + ", ".join(f"{k} {v['max_abs']:.2g}" for k, v in got.items() if "_" in k and isinstance(v, dict))


def _heldout():
    _, rows = trace.load(R / "adapters/heldout.jsonl"); L = {(r["adapter"], r["task"]): r["loss_sum"] / r["tokens"] for r in rows}; tasks = sorted({t for _, t in L})
    need(len(rows) == len(L) == 72 and len(tasks) == 8, "expected 9 models x 8 tasks")
    for t in tasks: need(len({r["tokens"] for r in rows if r["task"] == t}) == 1, f"{t}: models were scored on different tokens")
    return {t: {"base": round(L[None, t], 3), "own": round(L[t, t], 3), "rank_of_own": 1 + sum(L[a, t] < L[t, t] for a in tasks)} for t in tasks}


@check
def trained_adapters():
    """held-out loss of the 8 trained adapters: each beats the base model on its own task"""
    if not (R / "adapters/heldout.jsonl").exists(): raise Pending
    got, c = _heldout(), json.loads(CLAIMS.read_text()).get("heldout"); need(got == c, f"claimed {c}, recomputed {got}")
    for t, v in got.items(): need(v["own"] < v["base"], f"{t}: the adapter is no better than the base model")
    return f"own adapter beats base on 8/8 tasks, is the best of the 8 on {sum(v['rank_of_own'] == 1 for v in got.values())}"


def _paging():
    h, rows = trace.load(R / "engine/paging.jsonl"); c, reqs, end = h["config"], rows[:-1], rows[-1]; p = end["pool"]
    names = [r["adapter"] for r in reqs]; need(len(set(names)) == c["adapters"] and all(names.count(n) == 2 for n in set(names)), "expected two requests per adapter")
    need(all(len(r["tokens"]) == r["max_new"] for r in reqs), "a request lost tokens")
    need(end["slots_checked"] == end["slots_identical"] == p["misses"] + p["prefetches"], "a slot was not checked, or held the wrong bytes")
    need(p["misses"] + p["prefetches"] - p["evictions"] <= c["slots"] and end["most_adapters_running"] <= c["slots"], "more adapters than slots")
    need(end["free_blocks"] == end["blocks"], "KV blocks leaked"); alone = [r for r in reqs if "alone" in r]; diff = [r for r in alone if r["alone"] != r["tokens"]]
    need(all(r["margin_there"] <= c["near_tie_margin"] for r in diff), "a token changed away from a near-tie")
    return {"adapters": c["adapters"], "slots": c["slots"], "requests": len(reqs), "loads": end["slots_checked"], "evictions": p["evictions"], "rerun_alone": len(alone), "rerun_different": len(diff)}


@check
def paging():
    """256 adapters through 28 GPU slots: every load bit-identical to host RAM, reruns alone differ only at near-ties"""
    if not (R / "engine/paging.jsonl").exists(): raise Pending
    got, c = _paging(), json.loads(CLAIMS.read_text()).get("paging"); need(got == c, f"claimed {c}, recomputed {got}")
    return f"{got['adapters']} adapters, {got['loads']} loads all identical, {got['rerun_different']}/{got['rerun_alone']} reruns differ at a near-tie"


def _divergence(mode):
    """{run: counts against the same requests alone}, all in the same mode"""
    runs, shas = {}, set()
    for p in sorted((R / "divergence").glob(f"{mode}_*.jsonl")):
        h, rows = trace.load(p); c = h["config"]; need(c["mode"] == mode and p.stem.startswith(f"{mode}_{c['run']}"), f"{p.name}: wrong label")
        shas.add((c["prompts_sha"], json.dumps(c["adapter_sha"], sort_keys=True))); d = runs.setdefault(c["run"], {})
        for r in rows[:-1]:
            need(r["id"] not in d and len(r["tokens"]) == len(r["sha"]) == c["new_tokens"], f"{p.name}: request {r['id']} repeated or incomplete"); d[r["id"]] = r
        if c["run"] == "stress": x = rows[-1]; need(x["preemptions"] > 0 and x["pool"]["evictions"] > 0, "the stress run did not preempt or evict")
    need(len(shas) == 1, "runs used different prompts or adapters")
    for run, d in runs.items(): need(sorted(d) == list(range({"alone2": 64, "padded": 128, "crowd": 128, "stress": 256}.get(run, 512))), f"{mode} {run}: requests missing")
    alone = runs.pop("alone"); out = {k: divergence(alone, v) for k, v in sorted(runs.items()) if k != "crowd"}
    if "crowd" in runs: out["padded_vs_crowd"] = divergence(runs["padded"], runs["crowd"])
    return out


@check
def standard_divergence():
    """standard mode: share of 512 answers that change with the batch, and whether the same run twice agrees"""
    if not (R / "divergence").exists(): raise Pending
    got = _divergence("standard"); need(got == json.loads(CLAIMS.read_text()).get("divergence_standard"), "claims differ from traces")
    need(got["alone2"]["vectors_same_bits"] == got["alone2"]["vectors"], "the machine does not even agree with itself")
    return ", ".join(f"{k} {v['answers_changed']}/{v['n']}" for k, v in got.items())


@check
def invariance():
    """invariant mode: 0 logit vectors differ between alone and every batched run"""
    if not list((R / "divergence").glob("invariant_*.jsonl")): raise Pending
    got = _divergence("invariant"); need(got == json.loads(CLAIMS.read_text()).get("divergence_invariant"), "claims differ from traces")
    for k, v in got.items(): need(v["vectors_same_bits"] == v["vectors"] and not v["texts64_changed"], f"{k}: {v['vectors'] - v['vectors_same_bits']} logit vectors differ")
    return ", ".join(f"{k} 0/{v['vectors']} differ" for k, v in got.items())


def _requests(k, h, reqs):
    """The arrival schedule must be exactly what the seed gives, so no slow request was dropped or moved."""
    c = h["config"]; need([r["rid"] for r in reqs] == list(range(c["n"])), f"{k}: requests missing")
    for r, w in zip(reqs, poisson_requests(_prompts(), c["rate"], c["n"], c["seed"])):
        need((r["arrival"], r["prompt"], r["max_new"]) == (w.arrival, len(w.prompt), w.max_new), f"{k}: request {r['rid']} is not from the seed")
        need(len(r["tokens"]) == len(r["times"]) == r["max_new"], f"{k}: request {r['rid']} lost or repeated tokens")
        need(r["times"] == sorted(r["times"]) and r["times"][0] > r["arrival"], f"{k}: request {r['rid']} has impossible times")


def _load_runs():
    out = {}
    for p in sorted((R / "load").glob("*.jsonl")):
        h, rows = trace.load(p, timed=True); tail, reqs, k = rows[-1], rows[:-1], p.stem; _requests(k, h, reqs)
        need(tail["free_at_end"] == h["config"]["blocks"], f"{k}: KV blocks leaked")
        need(tail["preemptions"] == sum(r["preempted"] for r in reqs), f"{k}: preemption counts disagree")
        out[k] = summarize(reqs) | {"preemptions": tail["preemptions"]}
    return out


def _bench():
    out, load = {}, {}
    for p in sorted((R / "bench").glob("*.jsonl")):
        h, rows = trace.load(p, timed=True); c, tail, reqs, k = h["config"], rows[-1], rows[:-1], p.stem; _requests(k, h, reqs)
        need(k == f"{c['system']}_r{c['rate']}", f"{k}: file name does not match its config")
        if c["system"] == "ours": need(tail["server_metrics"]["invariant_kv_blocks_free"] == c["blocks"], f"{k}: KV blocks leaked")
        else: need(sum(tail["batches"]) == c["n"] and max(tail["batches"]) <= c["max_batch"], f"{k}: batches do not add up")
        load.setdefault(c["system"], set()).add((c["rate"], c["n"], c["seed"])); out[k] = summarize(reqs)
    need(len({frozenset(v) for v in load.values()}) <= 1, "systems were not given the same load"); return out


def _prompts(): return trace.load(R / "reference/fp32.jsonl")[1]


@check
def load_runs():
    """engine under Poisson load: arrivals match the seed, no token lost, no KV leak, no swapping, metrics match claims"""
    got, c = _load_runs(), json.loads(CLAIMS.read_text()).get("load"); need(got, "no load traces"); need(got == c, "claims differ from traces")
    return ", ".join(f"{k} {v['tok_s']} tok/s" for k, v in got.items())


@check
def serving_metrics():
    """HTTP server vs Hugging Face static batching: same seeded load, no swapping, metrics recomputed from request traces"""
    got, c = _bench(), json.loads(CLAIMS.read_text()).get("bench"); need(got, "no benchmark traces"); need(got == c, "claims differ from traces")
    return ", ".join(f"{k} TTFT p50 {v['ttft_p50']:.0f} ms" for k, v in got.items() if k.endswith("_r4"))


def _sweep():
    from invariant.load import zipf_adapters
    names = sorted({r["adapter"] for r in trace.load(R / "engine/paging.jsonl")[1][:-1]}, key=lambda n: (n.startswith("syn"), n)); out = {}
    for p in sorted((R / "pcie").glob("*.jsonl")):
        if p.stem == "calibration": continue
        h, rows = trace.load(p, timed=True); c, tail, reqs, k = h["config"], rows[-1], rows[:-1], p.stem; _requests(k, h, reqs)
        want = poisson_requests(_prompts(), c["rate"], c["n"], c["seed"]); zipf_adapters(want, names, c["zipf"], c["seed"])
        need([r["adapter"] for r in reqs] == [w.adapter for w in want], f"{k}: adapters are not from the seed"); out[k] = summarize(reqs)
        if "pool" in tail:
            need(tail["free_at_end"] == c["blocks"], f"{k}: KV blocks leaked")
            need(tail["pool"]["hits"] + tail["pool"]["misses"] == c["n"] + tail["preemptions"], f"{k}: pool counters do not add up")
            out[k] |= {"loads": tail["pool"]["misses"] + tail["pool"]["prefetches"], "max_running": max(x[2] for x in tail["steps"])}
        else:
            need(sum(tail["batches"]) == c["n"], f"{k}: batches do not add up")
            out[k] |= {"swaps": len(tail["swap_ms"]), "swap_ms_p50": pct(tail["swap_ms"], 50), "mean_batch": round(c["n"] / len(tail["batches"]), 2)}
    return out


@check
def peft_baseline():
    """our engine vs PEFT adapter swapping on the same 40 requests"""
    if not (R / "pcie/peft_swap.jsonl").exists(): raise Pending
    got, c = {k: v for k, v in _sweep().items() if "peft" in k}, json.loads(CLAIMS.read_text()).get("peft"); need(got == c, "claims differ from traces")
    return f"TTFT p50 ours {got['ours_vs_peft']['ttft_p50']:.0f} ms, PEFT {got['peft_swap']['ttft_p50']:.0f} ms"


@check
def pcie_model():
    """the paging prediction follows from its constants, and the sweep matches the claims"""
    if not (R / "pcie/s28_z1.0.jsonl").exists(): raise Pending
    p = json.loads((R / "pcie/prediction.json").read_text()); got = {k: v for k, v in _sweep().items() if "peft" not in k}; out = []
    for x in p["predictions"]:
        need(x == predict(p["constants"], x["rate"], x["slots"], x["zipf"]), "prediction does not follow from the constants")
        k = f"s{x['slots']}_z{x['zipf']}"; need(k in got, f"{k} was predicted but not measured")
        out.append(f"{k} {'queue' if x['queue_builds'] else 'ok'}/{got[k]['ttft_p99']:.0f} ms")
    need(len(got) == len(out), "a setting was measured but not predicted"); need(got == json.loads(CLAIMS.read_text()).get("paging_sweep"), "claims differ from traces")
    return "predicted/measured p99: " + ", ".join(out)


def _cost():
    from invariant.load import zipf_adapters
    names = sorted({r["adapter"] for r in trace.load(R / "engine/paging.jsonl")[1][:-1]}, key=lambda n: (n.startswith("syn"), n))[:28]; runs, shapes = {}, {}
    for p in sorted((R / "cost").glob("*.jsonl")):
        h, rows = trace.load(p, timed=True); c = h["config"]; k = p.stem; need(k == f"{c['mode']}_{c['what']}_{c['rep']}", f"{k}: wrong label")
        if c["what"] == "step":
            for r in rows: shapes.setdefault(r["shape"], {}).setdefault(c["mode"], []).extend(r["ms"])
            continue
        reqs = rows[:-1]; want = poisson_requests(_prompts(), c["rate"] or 1, c["n"], c["seed"]); zipf_adapters(want, names, 1.0, c["seed"]); need(len(reqs) == c["n"], f"{k}: requests missing")
        for r, w in zip(reqs, want):
            need((r["arrival"], r["adapter"], r["prompt"], r["max_new"]) == (w.arrival if c["rate"] else 0.0, w.adapter, len(w.prompt), w.max_new), f"{k}: request {r['rid']} is not from the seed")
            need(len(r["tokens"]) == len(r["times"]) == r["max_new"], f"{k}: request {r['rid']} lost tokens")
        need(rows[-1]["free_at_end"] == c["blocks"], f"{k}: KV blocks leaked"); runs[k] = summarize(reqs)
    cap = {m: [runs[f"{m}_full_{i}"]["tok_s"] for i in (0, 1)] for m in ("standard", "paged", "invariant")}; best = max(("standard", "paged"), key=lambda m: sum(cap[m]))
    return {"tok_s": cap, "fastest_not_invariant": best, "throughput_pct": round(100 * sum(cap["invariant"]) / sum(cap[best]), 1), "rate6": {m: runs[f"{m}_rate6_0"] for m in cap},
            "step_ms": {s: {m: round(statistics.median(v), 1) for m, v in d.items()} for s, d in shapes.items()}}


@check
def cost_of_invariance():
    """Y%: throughput of invariant mode against the FASTEST mode without the guarantee, same saturating traffic, two runs each"""
    if not (R / "cost").exists(): raise Pending
    got = _cost(); need(got == json.loads(CLAIMS.read_text()).get("cost"), "claims differ from traces")
    return f"{got['throughput_pct']}% of the fastest other mode ({got['fastest_not_invariant']}); tok/s {got['tok_s']}"


@check
def injected_bugs():
    """11 broken copies of the engine: each fails the same-bits check, the right-answers check, or crashes; the clean copy passes"""
    if not (R / "engine/bugs.jsonl").exists(): raise Pending
    h, rows = trace.load(R / "engine/bugs.jsonl"); cap = h["config"]["limits"]["fp16_max_abs"]; got = {}
    need(sorted(r["bug"] for r in rows) == sorted(h["config"]["bugs"]), "a bug is missing"); need(len(rows) == 12, "expected the clean engine and 11 bugs")
    for r in rows:
        wrong = r["max_abs"] is not None and (r["max_abs"] == "nan" or r["max_abs"] > cap)
        got[r["bug"]] = [k for k, v in (("bits", r["differ"]), ("right", wrong), ("crash", r["crash"])) if v]
        if r["bug"] == "clean": need(not got["clean"] and r["vectors"] and r["preemptions"] and r["evictions"], "the clean engine must pass while preempting and evicting")
        else: need(got[r["bug"]], f"nobody noticed {r['bug']}")
    need(got == json.loads(CLAIMS.read_text()).get("bugs"), "claims differ from traces"); del got["clean"]
    return "11/11 caught; only by bits: " + ", ".join(k for k, v in got.items() if v == ["bits"]) + "; only by right: " + ", ".join(k for k, v in got.items() if v == ["right"])


def _vllm(mode):
    h, rows = trace.load(R / f"vllm/{mode}.jsonl")          # bits only: its speed rows are not used, the stock run swapped
    need(h["config"]["mode"] == mode, "wrong label"); by = lambda k: [r for r in rows if r.get("run") == k]; out, rep = {}, {}
    for r in by("repeat"): rep.setdefault("adapter" if r["adapter"] else "base", {}).setdefault(r["id"], []).append(json.dumps([r["tokens"], r["lp"]]))
    need(all(len(v) == 3 and all(len(x) == 24 for x in v.values()) for v in rep.values()) and len(rep) == 2, "repeats missing"); out["distinct_in_24"] = {k: [len(set(x)) for x in v.values()] for k, v in rep.items()}
    a, b = ({r["id"]: {"tokens": r["tokens"], "sha": r["lp"]} for r in by(k)} for k in ("alone", "batch")); need(sorted(a) == sorted(b) == list(range(128)), "requests missing"); out["alone_vs_batch"] = divergence(a, b)
    return out


def _vllm_speed():
    out = {}
    for s in ("vllm_stock", "vllm_invariant", "ours_paged", "ours_invariant"):
        h, rows = trace.load(R / f"vllm/speed_{s}.jsonl", timed=True); need(h["config"]["system"] == s and h["config"]["requests"] == 384, f"{s}: wrong label"); need(len(rows) == 3 and all(r["tokens"] == 384 * 64 for r in rows), f"{s}: incomplete"); out[s] = [round(r["tokens"] / r["seconds"], 1) for r in rows]
    return out


@check
def vllm_on_this_laptop():
    """vLLM 0.36.0, same prompts and adapters: repeats, alone vs batch, speed. Reported as measured, no limit applied"""
    if not (R / "vllm").exists(): raise Pending
    got = {"stock": _vllm("stock"), "invariant": _vllm("invariant"), "tok_s": _vllm_speed()}; need(got == json.loads(CLAIMS.read_text()).get("vllm"), "claims differ from traces")
    return "; ".join(f"{m}: distinct results in 24 {v['distinct_in_24']}, answers changed {v['alone_vs_batch']['answers_changed']}/128" for m, v in got.items() if m != "tok_s") + f"; tok/s {got['tok_s']}"


@check
def readme():
    """the README's numbers are the claims' numbers"""
    c, t = json.loads(CLAIMS.read_text()), (trace.ROOT / "README.md").read_text(encoding="utf8"); s, i, q, v = c["divergence_standard"], c["divergence_invariant"], c["peft"], c["vllm"]; served = s["served"]; m = c["cost"]["step_ms"]["one prompt of 500"]
    stress = trace.load(R / "divergence/invariant_stress.jsonl")[1][-1]; n = sum(r["vectors"] for r in i.values()); ours, theirs = (statistics.median(v["tok_s"][k]) for k in ("ours_invariant", "vllm_invariant"))
    want = [f"{served['answers_changed']} of 512 under live traffic: **{served['answers_changed_pct']}%** (95% interval {served['ci95'][0]} to {served['ci95'][1]}%)", f"**{i['served']['answers_changed']} of 512**. Of {n:,} logit vectors compared, {n - sum(r['vectors_same_bits'] for r in i.values())} differ",
            f"{stress['preemptions']} preemptions and {stress['pool']['evictions']} evictions", f"**{c['cost']['throughput_pct']}%** of the throughput", f"{c['correctness_exact']['fp32_batch16']:.5f} in fp32, {c['correctness_exact']['fp16_batch64']:.2f} in fp16",
            f"managed {q['peft_swap']['tok_s']} tokens/s on 40 requests where this engine did {q['ours_vs_peft']['tok_s']}", f"({q['peft_swap']['swap_ms_p50']:.0f} ms)", f"{c['bench']['hf_static_r4']['tpot_p50']:.0f} against {c['bench']['ours_r4']['tpot_p50']:.0f} ms at 4",
            "| " + ", ".join(map(str, v["stock"]["distinct_in_24"]["adapter"])) + " | " + ", ".join(map(str, v["invariant"]["distinct_in_24"]["adapter"])) + " |", f"| {v['stock']['alone_vs_batch']['answers_changed']} | {v['invariant']['alone_vs_batch']['answers_changed']} |",
            f"about {round(ours, -1):,.0f} against {round(theirs, -1):.0f} tokens/s"]
    for w in want: need(w in t, f"README does not say: {w}")
    need(round(100 * (m["invariant"] / m["paged"] - 1)) == 43, "the plot title says 43%"); return f"{len(want)} statements match"


def live():
    """re-run 4 reference prompts in fp32 on this GPU; logits must match bit for bit"""
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained("models/qwen2.5-0.5b-instruct", dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
    _, rows = trace.load(R / "reference/fp32.jsonl"); n = 0
    with torch.inference_mode():
        for r in rows[:4]:
            past, x = None, torch.tensor([r["prompt_tokens"]], device="cuda")
            for t, s in zip(r["tokens"], r["logit_sha"]):
                o = m(input_ids=x, past_key_values=past, use_cache=True); past = o.past_key_values
                l = o.logits[0, -1].float()
                need(trace.tensor_sha(l) == s and int(l.argmax()) == t, f"prompt {r['id']} token {n % 64} differs"); n += 1
                x = torch.tensor([[t]], device="cuda")
    return f"{n} logit vectors identical"


def main(argv):
    fails = 0
    for f in CHECKS + ([live] if "--live" in argv else []):
        try: s, d = "PASS", f()
        except Pending: s, d = "PENDING", "no data yet"
        except Exception as e: s, d, fails = "FAIL", f"{type(e).__name__}: {e}", fails + 1
        print(f"{s:8s}{f.__name__:25s}{d}\n        {f.__doc__}")
    print("RESULT:", "FAIL" if fails else "OK (pending checks are not passes)"); return bool(fails)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
