"""Night 2: is our engine CORRECT? Compare with Hugging Face fp32. Limits were fixed before the first run.

fp32_alone    our code in fp32: rounding noise is tiny, so any real bug stands out
fp16_alone    the precision we serve
fp16_batch64  all 64 prompts in one batch: exercises packing, padding and masks

With --exact: invariant mode, in batches only. Its bits do not depend on the batch, so running alone would repeat the same numbers.
"""
import json, os, random, sys, tempfile
import numpy as np, torch
from transformers import AutoModelForCausalLM
from invariant import trace
from invariant.exact import ExactModel
from invariant.model import Model
EXACT = "--exact" in sys.argv
M = "models/qwen2.5-0.5b-instruct"
LIMITS = {"fp32_max_abs": 0.01, "fp16_max_abs": 0.5, "near_tie_margin": 0.5}


@torch.inference_mode()
def hf_reference(rows):
    """Reference logits live in a disk-backed array (2.5 GB): Linux can drop those pages, unlike ordinary RAM."""
    m = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32, attn_implementation="sdpa").cuda().eval(); out = {}
    f = tempfile.NamedTemporaryFile(dir=os.path.expanduser("~"), prefix=".invariant_ref_")      # deleted when closed
    mm = np.memmap(f, np.float32, "w+", shape=(len(rows), 64, m.config.vocab_size)); out["_file"] = f
    for n, r in enumerate(rows):
        x = torch.tensor([r["prompt_tokens"] + r["tokens"][:-1]], device="cuda")
        mm[n] = m(input_ids=x, use_cache=False).logits[0, len(r["prompt_tokens"]) - 1:].float().cpu().numpy()
        out[r["id"]] = torch.from_numpy(mm[n])
    mm.flush(); return out


def fragment(m, seed=0):
    random.Random(seed).shuffle(m.mgr.free)     # neighbours in a request are not neighbours in memory


def run(m, rows, forced, ref=None):
    """Decode all rows together through the paged cache. forced: feed the reference tokens.
    With ref, compares each step and keeps only summaries: all logits at once would be 2.5 GB per pass."""
    st = {r["id"]: {"max_abs": 0.0, "sq": 0.0, "agree": 0, "sha": []} for r in rows}; toks = {r["id"]: [] for r in rows}
    work = [(r["id"], r["prompt_tokens"]) for r in rows]
    for t in range(64):
        out = m.step(work); nxt = out.argmax(-1).tolist(); work = []
        if ref is not None: out = out.cpu()
        for i, r in enumerate(rows):
            k = r["id"]; toks[k].append(nxt[i])
            if ref is not None:
                s, d = st[k], (out[i] - ref[k][t]).abs()
                s["max_abs"] = max(s["max_abs"], float(d.max())); s["sq"] += float(d.pow(2).mean())
                s["agree"] += nxt[i] == int(ref[k][t].argmax()); s["sha"].append(trace.tensor_sha(out[i]))
            work.append((k, [r["tokens"][t] if forced else nxt[i]]))
    m.mgr.check()
    for r in rows: m.mgr.release(r["id"])
    return st, toks


def main():
    torch.cuda.set_per_process_memory_fraction(0.80)
    _, rows = trace.load("results/reference/fp32.jsonl")
    ref = hf_reference(rows); torch.cuda.empty_cache()
    tr = trace.Trace(f"results/engine/correctness{'_exact' * EXACT}.jsonl", "engine_vs_hf_fp32", {"limits": LIMITS, "block_size": 16})
    alone = {}
    for name, dt, blocks, groups in (("fp32_batch16", torch.float32, 1000, [rows[i:i + 16] for i in range(0, 64, 16)]), ("fp16_batch64", torch.float16, 5000, [rows])) if EXACT else (("fp32_alone", torch.float32, 256, [[r] for r in rows]),
                                     ("fp16_alone", torch.float16, 256, [[r] for r in rows]),
                                     ("fp16_batch64", torch.float16, 5000, [rows])):
        m = (ExactModel if EXACT else Model)(M, blocks, dtype=dt); fragment(m); worst = 0
        for g in groups:
            forced, picks = run(m, g, True, ref)
            # Fed the reference tokens and agreeing at every step, a free run would be the same run. Only a request
            # that disagreed somewhere (or shares a batch with one) needs the second, free-running pass.
            greedy = picks if all(picks[r["id"]] == r["tokens"] for r in g) else run(m, g, False)[1]
            for r in g:
                i, want = r["id"], r["tokens"]; f = forced[i]
                div = next((t for t in range(64) if greedy[i][t] != want[t]), None)
                rec = {"config": name, "id": i, "max_abs": f["max_abs"], "rms": (f["sq"] / 64) ** 0.5, "argmax_agree": f["agree"], "positions": 64,
                       "first_divergence": div, "ref_margin_there": None if div is None else r["margins"][div]}
                if name == "fp16_alone": alone[i] = (f["sha"], greedy[i])
                if name == "fp16_batch64" and not EXACT:      # preview only: the real divergence study is night 8
                    rec["bits_equal_to_alone"] = sum(a == b for a, b in zip(f["sha"], alone[i][0])); rec["text_equal_to_alone"] = greedy[i] == alone[i][1]
                tr.write(rec); worst = max(worst, rec["max_abs"])
        print(name, "max|d|", round(worst, 5), "peak MB", torch.cuda.max_memory_allocated() // 10**6, flush=True)
        del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    print("trace", tr.close()[:16])


if __name__ == "__main__": main()
