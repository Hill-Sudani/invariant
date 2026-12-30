"""Night 11: speed on the same 384 requests (prompts 128-511, 64 tokens each, all waiting at the start, at most 64 at once).

    python scripts/vllm_speed.py vllm_stock|vllm_invariant          in the vLLM environment
    python scripts/vllm_speed.py ours_paged|ours_invariant          in ours
Separate from vllm_check.py because timed runs are void if the machine swapped, while bits do not care.
"""
import json, os, sys, time
system = sys.argv[1]; who, mode = system.split("_")
if system == "vllm_invariant": os.environ["VLLM_BATCH_INVARIANT"] = "1"
from invariant import trace
TASKS = ["brainstorming", "classification", "closed_qa", "creative_writing", "general_qa", "information_extraction", "open_qa", "summarization"]
NEW = 64


def vllm(rows):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    kw = {"attention_config": {"backend": "TRITON_ATTN"}} if mode == "invariant" else {}; sp = SamplingParams(temperature=0, max_tokens=NEW, ignore_eos=True)
    llm = LLM(model="models/qwen2.5-0.5b-instruct", dtype="float16", max_model_len=1024, gpu_memory_utilization=0.80, max_num_seqs=64, enable_lora=True, max_loras=8, max_lora_rank=16, enforce_eager=True, enable_prefix_caching=False, seed=0, **kw)
    lora = {t: LoRARequest(t, i + 1, f"{os.getcwd()}/adapters/{t}") for i, t in enumerate(TASKS)}
    def run(rs):
        out = llm.generate([{"prompt_token_ids": r["prompt_tokens"]} for r in rs], sp, lora_request=[lora.get(r["adapter"]) for r in rs], use_tqdm=False); return sum(len(o.outputs[0].token_ids) for o in out)
    return run


def ours(rows):
    import torch
    from invariant.exact import MODES
    from invariant.kv import BlockManager
    from invariant.lora import HostStore
    from invariant.scheduler import Engine, Request
    torch.cuda.set_per_process_memory_fraction(0.80); m = MODES[mode]("models/qwen2.5-0.5b-instruct", 2400, adapter_slots=8); store = HostStore([f"adapters/{t}" for t in TASKS], m.cfg)
    def run(rs):
        m.mgr = BlockManager(2400, 16); e = Engine(m, pool=store.pool(m.slots)); reqs = [Request(r["id"], r["prompt_tokens"], NEW, adapter=r["adapter"]) for r in rs]
        for r in reqs: e.sched.submit(r)
        while e.busy(): e.step(time.perf_counter)
        return sum(len(r.out) for r in reqs)
    return run


def main():
    rows = [json.loads(l) for l in open("data/prompts512.jsonl")]; run = {"vllm": vllm, "ours": ours}[who](rows); run(rows[:128])       # warm-up
    tr = trace.Trace(f"results/vllm/speed_{system}.jsonl", "vllm_speed", {"system": system, "requests": 384, "new_tokens": NEW, "max_running": 64})
    for rep in range(3): t = time.perf_counter(); n = run(rows[128:]); s = time.perf_counter() - t; tr.write({"rep": rep, "tokens": n, "seconds": round(s, 3)}); print(system, round(n / s, 1), flush=True)
    tr.close()


if __name__ == "__main__": main()
