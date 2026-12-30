"""fp32 greedy reference (Hugging Face, one request at a time) + precision check of fp16 and bf16 against it.

The reference answers "is the engine CORRECT?" (within a tolerance).
It is NOT what invariance is tested against: that compares the engine with itself, bit for bit.
"""
import json, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from invariant.trace import Trace, tensor_sha
MODEL, NEW = "models/qwen2.5-0.5b-instruct", 64
torch.cuda.set_per_process_memory_fraction(0.80)    # hard cap: a real OOM beats silent paging to host RAM
torch.backends.cuda.matmul.allow_tf32 = False
tok = AutoTokenizer.from_pretrained(MODEL)
prompts = [json.loads(l) for l in open("data/prompts.jsonl", encoding="utf8")]
cfg = {"model": open("models/REVISION").read().strip(), "new_tokens": NEW, "attn": "sdpa"}


def load(dt):
    return AutoModelForCausalLM.from_pretrained(MODEL, dtype=dt, attn_implementation="sdpa").cuda().eval()


@torch.inference_mode()
def greedy(m, ids):
    past, x, toks, shas, margins, logits = None, ids, [], [], [], []
    for _ in range(NEW):
        o = m(input_ids=x, past_key_values=past, use_cache=True); past = o.past_key_values
        l = o.logits[0, -1].float(); t2 = l.topk(2).values
        toks.append(int(l.argmax())); margins.append(round(float(t2[0] - t2[1]), 6)); shas.append(tensor_sha(l))
        x = torch.tensor([[toks[-1]]], device="cuda")          # fixed length, EOS ignored: every request has equal work
    return toks, margins, shas


m = load(torch.float32); tr = Trace("results/reference/fp32.jsonl", "reference_fp32", cfg)
allids = {}
for p in prompts:
    ids = tok.apply_chat_template([{"role": "user", "content": p["text"]}], add_generation_prompt=True, return_tensors="pt", return_dict=True)["input_ids"].cuda()
    toks, mg, sh = greedy(m, ids)
    allids[p["id"]] = (ids, toks)
    tr.write({"id": p["id"], "prompt_tokens": ids[0].tolist(), "tokens": toks, "margins": mg, "logit_sha": sh})
print("reference", tr.close()[:16], "peak MB", torch.cuda.max_memory_allocated() >> 20, flush=True)

# teacher-forced: same input tokens for every precision, so one early flip cannot cascade
def forced(m):
    out = {}
    with torch.inference_mode():
        for i, (ids, toks) in allids.items():
            x = torch.cat([ids, torch.tensor([toks[:-1]], device="cuda")], 1)
            out[i] = m(input_ids=x, use_cache=False).logits[0, ids.shape[1] - 1:].float().cpu()
    return out
ref = forced(m); del m; torch.cuda.empty_cache()
tr = Trace("results/reference/precision.jsonl", "precision_vs_fp32", cfg)
for name, dt in (("fp16", torch.float16), ("bf16", torch.bfloat16)):
    m = load(dt); got = forced(m); del m; torch.cuda.empty_cache()
    n = agree = bad = 0; worst = 0.0
    for i in ref:
        nf = int((~torch.isfinite(got[i])).any(-1).sum()); a = int((got[i].argmax(-1) == ref[i].argmax(-1)).sum())
        d = float((got[i] - ref[i]).abs().max()); rms = float((got[i] - ref[i]).pow(2).mean().sqrt())
        tr.write({"dtype": name, "id": i, "positions": len(ref[i]), "argmax_agree": a, "nonfinite_positions": nf, "max_abs": d, "rms": rms})
        n += len(ref[i]); agree += a; bad += nf; worst = max(worst, d)
    print(name, f"argmax agree {agree}/{n}  nonfinite {bad}  max|dlogit| {worst:.3f}", flush=True)
print("precision", tr.close()[:16])
