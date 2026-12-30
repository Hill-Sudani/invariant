"""Night 6: train one real adapter per Dolly task type (8 of them), then score every adapter on every task.

    python scripts/train_adapters.py [task ...]     # train
    python scripts/train_adapters.py --score        # held-out loss, 9 models x 8 tasks -> results/adapters/heldout.jsonl

Same recipe as the QLoRA project (rank 16, all linear layers) without the 4-bit part: this model is small enough to train as it is.
The 64 benchmark prompts and the held-out examples are never trained on.
"""
import json, math, random, sys, time
from collections import defaultdict
import torch, torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from invariant import trace
from invariant.lora import MODULES
M, DATA = "models/qwen2.5-0.5b-instruct", "../qlora-finetuning/data/databricks-dolly-15k.jsonl"
STEPS, BATCH, MAXLEN, HELD, LR, SEED = 200, 4, 384, 48, 2e-4, 0


def data(tok):
    bench = {json.loads(l)["text"] for l in open("data/prompts.jsonl", encoding="utf8")}; by = defaultdict(list)
    for l in open(DATA, encoding="utf8"):
        r = json.loads(l); text = r["instruction"] + ("\n\n" + r["context"] if r["context"] else "")
        if any(b in text or text in b for b in bench) or len(text) + len(r["response"]) > 6 * MAXLEN: continue
        by[r["category"]].append((text, r["response"]))
    out = {}
    for k in sorted(by):
        random.Random(SEED).shuffle(by[k]); rows = []
        for text, ans in by[k]:
            p = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, return_dict=True)["input_ids"]; a = tok.encode(ans) + [tok.convert_tokens_to_ids("<|im_end|>")]
            if len(p) + len(a) <= MAXLEN: rows.append((p, a))
            if len(rows) == HELD + STEPS * BATCH: break
        out[k] = (rows[:HELD], rows[HELD:])
    return out


def loss(m, batch):
    """-> (summed loss, answer tokens). Scores only positions that predict the answer: all logits would not fit in memory."""
    L = max(len(p) + len(a) for p, a in batch); ids = torch.zeros(len(batch), L, dtype=torch.long); lab = torch.full((len(batch), L), -100); mask = torch.zeros(len(batch), L, dtype=torch.long)
    for i, (p, a) in enumerate(batch): n = len(p) + len(a); ids[i, :n] = torch.tensor(p + a); lab[i, len(p):n] = torch.tensor(a); mask[i, :n] = 1
    core = m.get_base_model() if isinstance(m, PeftModel) else m
    h = core.model(input_ids=ids.cuda(), attention_mask=mask.cuda(), use_cache=False).last_hidden_state[:, :-1]; y = lab[:, 1:].cuda(); keep = y != -100
    return F.cross_entropy(core.lm_head(h[keep]).float(), y[keep], reduction="sum"), int(keep.sum())


def pieces(batch, most=400):
    """Split a batch so no piece exceeds `most` padded tokens: four long examples do not fit in 4 GB. Gradients add up the same."""
    out = []
    for r in sorted(batch, key=lambda r: len(r[0]) + len(r[1])):
        if out and (len(out[-1]) + 1) * (len(r[0]) + len(r[1])) <= most: out[-1].append(r)
        else: out.append([r])
    return out


def base(): return AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16, attn_implementation="sdpa").cuda()


def train(task, rows):
    torch.manual_seed(SEED); m = base(); t0 = time.time()
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=[x.split(".")[1] for x in MODULES], task_type="CAUSAL_LM"))
    ps = [p for p in m.parameters() if p.requires_grad]
    for p in ps: p.data = p.data.float()                    # small updates vanish in 16 bits
    opt = torch.optim.AdamW(ps, lr=LR, weight_decay=0.0); order = random.Random(SEED); log = []; m.train()
    for s in range(STEPS):
        for g in opt.param_groups: g["lr"] = LR * min(1, (s + 1) / 10) * 0.5 * (1 + math.cos(math.pi * s / STEPS))
        batch = order.sample(rows, BATCH); n = sum(len(a) for _, a in batch); tot = 0
        for part in pieces(batch):
            with torch.autocast("cuda", dtype=torch.bfloat16): l, _ = loss(m, part)
            (l / n).backward(); tot += l.item()
        torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); opt.zero_grad(set_to_none=True); log.append(tot / n)
        if not math.isfinite(log[-1]): raise RuntimeError(f"{task}: loss is not finite at step {s}")
    m = m.half(); m.save_pretrained(f"adapters/{task}")
    print(f"{task:24s} {len(rows):4d} examples  loss {sum(log[:20])/20:.3f} -> {sum(log[-20:])/20:.3f}  {time.time()-t0:.0f} s  peak MB {torch.cuda.max_memory_allocated()//10**6}", flush=True)


@torch.inference_mode()
def score(sets):
    tr = trace.Trace("results/adapters/heldout.jsonl", "heldout_loss", {"steps": STEPS, "batch": BATCH, "lr": LR, "seed": SEED, "held_out": HELD, "data": "Dolly-15k by category",
                     "adapter_sha": {t: trace.sha256_file(f"adapters/{t}/adapter_model.safetensors") for t in sets}})
    m = base().eval(); first = True
    for a in [None] + list(sets):
        if a: m = PeftModel.from_pretrained(m, f"adapters/{a}", adapter_name=a) if first else m; first or m.load_adapter(f"adapters/{a}", a); first = False; m.set_adapter(a); m.eval()
        res = {}
        for t, (held, _) in sets.items():
            tot = [loss(m, held[i:i + 8]) for i in range(0, HELD, 8)]; tr.write({"adapter": a, "task": t, "loss_sum": sum(float(l) for l, _ in tot), "tokens": sum(n for _, n in tot)}); res[t] = sum(float(l) for l, _ in tot) / sum(n for _, n in tot)
        print(f"{a or 'base model':24s}", " ".join(f"{v:.3f}" for v in res.values()), flush=True)
    print("trace", tr.close()[:16])


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.80); sets = data(AutoTokenizer.from_pretrained(M))
    if "--score" in sys.argv: score(sets)
    else:
        for t in sys.argv[1:] or sets: train(t, sets[t][1]); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
