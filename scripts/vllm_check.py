"""Night 11: the same question asked of vLLM, on this laptop. Runs in its own environment (vllm 0.36.0).

    python scripts/vllm_check.py stock|invariant

repeat   3 prompts, 24 times each, one request at a time, with the base model and with an adapter: how many distinct results?
         (the experiment of "Same Command, Different Answer")
alone    128 prompts one at a time                 batch    the same 128 together, up to 64 at once
speed    384 prompts together, after a warm-up: output tokens per second
A result is the token ids plus the log-probability of each chosen token, as raw float bits. vLLM's API does not return all logits.
Prefix caching is off: a cached prompt would take another path through the model than a fresh one.
"""
import json, os, struct, sys, time
mode = sys.argv[1]
if mode == "invariant": os.environ["VLLM_BATCH_INVARIANT"] = "1"
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from invariant import trace
TASKS = ["brainstorming", "classification", "closed_qa", "creative_writing", "general_qa", "information_extraction", "open_qa", "summarization"]
MODEL, NEW = "models/qwen2.5-0.5b-instruct", 64


def main():
    rows = [json.loads(l) for l in open("data/prompts512.jsonl")]; root = os.getcwd(); kw = {"attention_config": {"backend": "TRITON_ATTN"}} if mode == "invariant" else {}
    llm = LLM(model=MODEL, dtype="float16", max_model_len=1024, gpu_memory_utilization=0.80, max_num_seqs=64, enable_lora=True, max_loras=8, max_lora_rank=16, enforce_eager=True, enable_prefix_caching=False, seed=0, **kw)
    lora = {t: LoRARequest(t, i + 1, f"{root}/adapters/{t}") for i, t in enumerate(TASKS)}; sp = SamplingParams(temperature=0, max_tokens=NEW, ignore_eos=True, logprobs=1)
    def ask(rs):
        out = llm.generate([{"prompt_token_ids": r["prompt_tokens"]} for r in rs], sp, lora_request=[lora.get(r["adapter"]) for r in rs], use_tqdm=False); res = []
        for o in out:
            t = list(o.outputs[0].token_ids); res.append((t, [struct.pack("<d", lp[k].logprob).hex() for k, lp in zip(t, o.outputs[0].logprobs)]))
        return res
    tr = trace.Trace(f"results/vllm/{mode}.jsonl", "vllm", {"mode": mode, "vllm": "0.36.0", "new_tokens": NEW, "attention": kw or "default"}); ask(rows[:64])
    base = [r for r in rows if r["adapter"] is None][:3]
    for i, r in enumerate(base):
        for a in (None, TASKS[i]):
            for rep in range(24): t, lp = ask([r | {"adapter": a}])[0]; tr.write({"run": "repeat", "id": r["id"], "adapter": a, "rep": rep, "tokens": t, "lp": lp})
    for r in rows[:128]: t, lp = ask([r])[0]; tr.write({"run": "alone", "id": r["id"], "adapter": r["adapter"], "tokens": t, "lp": lp})
    for r, (t, lp) in zip(rows[:128], ask(rows[:128])): tr.write({"run": "batch", "id": r["id"], "adapter": r["adapter"], "tokens": t, "lp": lp})
    for rep in range(2): t0 = time.perf_counter(); n = sum(len(t) for t, _ in ask(rows[128:])); s = time.perf_counter() - t0; tr.write({"run": "speed", "rep": rep, "tokens": n, "seconds": round(s, 3)}); print(mode, "tok/s", round(n / s, 1), flush=True)
    print(mode, tr.close()[:16], flush=True)


if __name__ == "__main__": main()
