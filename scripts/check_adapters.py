"""Nights 5 and 6: does a batch that mixes adapters give each request what its own adapter would give alone?

Answer key: PEFT merges one adapter at a time into the fp32 weights and plain Hugging Face code runs the result. None of our
code is involved, so a misread file format, scale or matrix order would show. Limits are those of night 2, set before running.

fp32_alone  one request at a time, prompt in one step, answer in another (the prompt path)
fp32_mixed  all 36 requests (8 adapters and the base model) in one batch, token by token (the decode path)
fp16_mixed  the same as served
"""
import os, sys, tempfile
import numpy as np, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM
from invariant import trace
from invariant.lora import read_adapter
from invariant.model import Model
from scripts.check_engine import LIMITS, M, fragment
REAL = "--real" in sys.argv         # the 8 trained adapters instead of 8 synthetic ones
TASKS = ["brainstorming", "classification", "closed_qa", "creative_writing", "general_qa", "information_extraction", "open_qa", "summarization"]
ADAPTERS, PER, NEW = TASKS if REAL else [f"syn{i:03d}" for i in range(8)], 4, 32


@torch.inference_mode()
def answer(m, r, mm):
    past, x, out, margins = None, torch.tensor([r["prompt"]], device="cuda"), [], []
    for t in range(NEW):
        o = m(input_ids=x, past_key_values=past, use_cache=True); past = o.past_key_values; l = o.logits[0, -1].float()
        a, b = l.topk(2).values.tolist(); out.append(int(l.argmax())); margins.append(a - b); mm[r["id"], t] = l.cpu().numpy(); x = torch.tensor([[out[-1]]], device="cuda")
    r["tokens"], r["margins"] = out, margins


def reference(reqs, mm):
    base = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32, attn_implementation="sdpa").eval()
    clean = {k: v.clone() for k, v in base.state_dict().items()}; base.cuda()
    for a in [None] + ADAPTERS:
        base.load_state_dict(clean)                         # exact original weights, not an "unmerge" that leaves rounding behind
        m = base if a is None else PeftModel.from_pretrained(base, f"adapters/{a}").merge_and_unload()
        for r in reqs:
            if r["adapter"] == a: answer(m, r, mm)
        base = m


@torch.inference_mode()
def compare_whole(m, r, mm, slot):
    sl = [slot[r["adapter"]]]       # logits only where they are compared: every prompt position would not fit in memory
    out = torch.cat([m.step([(r["id"], r["prompt"])], slots=sl), m.step([(r["id"], r["tokens"][:-1])], all_logits=True, slots=sl)]); m.mgr.release(r["id"])
    return {r["id"]: [float((out - torch.from_numpy(mm[r["id"]]).cuda()).abs().max()), out.argmax(-1).tolist()]}


def compare(m, reqs, mm, slot):
    """Decode all of reqs together, feeding the reference tokens; compare every logit. Prompts go in steps of at most 1024 tokens, as in the scheduler."""
    st = {r["id"]: [0.0, []] for r in reqs}; parts = [[]]
    for r in reqs:
        if sum(len(x["prompt"]) for x in parts[-1]) + len(r["prompt"]) > 1024 and parts[-1]: parts.append([])
        parts[-1].append(r)
    for t in range(NEW):
        for part in parts if t == 0 else [reqs]:
            out = m.step([(r["id"], r["prompt"] if t == 0 else [r["tokens"][t - 1]]) for r in part], slots=[slot[r["adapter"]] for r in part]).cpu()
            for r, l in zip(part, out):
                s = st[r["id"]]; s[0] = max(s[0], float((l - torch.from_numpy(mm[r["id"], t])).abs().max())); s[1].append(int(l.argmax()))
    m.mgr.check()
    for r in reqs: m.mgr.release(r["id"])
    return st


def main():
    torch.cuda.set_per_process_memory_fraction(0.80)
    rows = trace.load("results/reference/fp32.jsonl")[1]; names = [None] + ADAPTERS
    reqs = [{"id": i, "adapter": names[i % 9], "prompt_id": rows[i]["id"], "prompt": rows[i]["prompt_tokens"]} for i in range(9 * PER)]
    with tempfile.NamedTemporaryFile(dir=os.path.expanduser("~"), prefix=".invariant_ref_") as f:
        mm = np.memmap(f, np.float32, "w+", shape=(len(reqs), NEW, 151936)); reference(reqs, mm); torch.cuda.empty_cache()
        tr = trace.Trace(f"results/engine/adapters{'_real' * REAL}.jsonl", "adapters_vs_merged_fp32", {"limits": LIMITS, "new_tokens": NEW, "adapters": ADAPTERS,
            "adapter_sha": {a: trace.sha256_file(f"adapters/{a}/adapter_model.safetensors") for a in ADAPTERS}, "synthetic": not REAL})
        for r in reqs: tr.write({"config": "reference", "id": r["id"], "adapter": r["adapter"], "prompt_id": r["prompt_id"], "tokens": r["tokens"], "margins": r["margins"],
                                 "changed_vs_base": None if r["adapter"] is None else r["tokens"] != rows[r["prompt_id"]]["tokens"][:NEW]})
        for name, dt, groups in (("fp32_alone", torch.float32, [[r] for r in reqs]), ("fp32_mixed", torch.float32, [reqs]), ("fp16_mixed", torch.float16, [reqs])):
            m = Model(M, 1500, dtype=dt, adapter_slots=len(ADAPTERS)); fragment(m); slot, worst = {None: None}, 0
            for i, a in enumerate(ADAPTERS): slot[a] = (i * 3 + 1) % 8; m.slots.load(slot[a], *read_adapter(f"adapters/{a}", m.cfg, 16))    # slot != adapter number
            for g in groups:
                for i, (d, toks) in (compare_whole(m, g[0], mm, slot) if name == "fp32_alone" else compare(m, g, mm, slot)).items():
                    bad = [reqs[i]["margins"][t] for t in range(NEW) if toks[t] != reqs[i]["tokens"][t]]
                    tr.write({"config": name, "id": i, "max_abs": d, "agree": NEW - len(bad), "margins_where_different": bad}); worst = max(worst, d)
            print(name, "max|d|", round(worst, 5), "peak MB", torch.cuda.max_memory_allocated() // 10**6, flush=True)
            del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        print("trace", tr.close()[:16])


if __name__ == "__main__": main()
