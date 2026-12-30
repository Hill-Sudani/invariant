# Invariant

A serving engine for one small language model and hundreds of LoRA adapters, built from scratch for a 4 GB laptop GPU. It has a mode in which **a request gets bit-for-bit the same answer no matter who else is being served**.

![Share of answers that change with the batch](docs/img/divergence.png)

## Results

| Question | Answer |
|---|---|
| How many answers change with the batch in standard mode? | 25 of 512 under live traffic: **4.9%** (95% interval 3.3 to 7.1%), at up to 64 tokens per answer |
| And in invariant mode? | **0 of 512**. Of 118,784 logit vectors compared, 0 differ by even one bit |
| Including interrupted requests and reloaded adapters? | Yes: 49 preemptions and 29 evictions in the stress run |
| What does it cost? | **93.0%** of the throughput of the fastest version of this engine without the guarantee |
| Are the answers right, not only repeatable? | Largest logit error against Hugging Face in fp32: 0.00056 in fp32, 0.21 in fp16 |
| How many adapters? | 256 LoRA adapters (8 trained, 248 synthetic) through 28 GPU slots |

Qwen2.5-0.5B-Instruct in fp16, on an RTX 3050 Laptop (4 GB, 60 W), WSL2. Same GPU, driver and library versions, greedy decoding.

**This is not a new idea.** vLLM has a batch-invariant mode, and it works: see [below](#where-vllm-still-wins). What this project adds is a small, readable version, tested through preemption and adapter paging, where every number can be recomputed.

## Why answers change

Floating-point addition depends on the order: `(a + b) + c` is not always `a + (b + c)`. GPU libraries choose the order that is fastest for the batch shape. Another batch, another order, another last bit. When two next words are nearly tied, that bit picks the word.

The fix: **fix the size of the pieces that are summed, never their number**, and always add them in the same order.

| Operation | How the order is fixed |
|---|---|
| Normalisation | one GPU program per row |
| Matrix multiply | one tile size for every batch, no split-K |
| LoRA | tiles of rows that share an adapter, no split-K |
| Attention | pieces of 64 tokens at absolute positions, so a token sees the same pieces whether it came with the prompt or was generated |

All four are in [exact.py](invariant/exact.py) and [kernels.py](invariant/kernels.py).

## What it costs

![Time per step with and without the guarantee](docs/img/cost.png)

Generating costs nothing extra. Reading a long prompt does, so the price depends on your traffic. The two runs of one mode differ by up to 7%.

Against this project's original standard mode, invariant mode is twice as fast. That only shows that the original attention was slow, so the number above uses a faster opponent.

## Many adapters on a small GPU

![Time to first token against adapter slots](docs/img/paging.png)

256 adapters take 4.5 GB, more than the whole GPU, so they live in main memory and are copied into 28 slots when needed. Before measuring, I [wrote down](docs/PRD.md) that 20 slots should be just enough at this load. The median agrees. The slowest 1% already suffer at 20 to 24 slots, which a model based on averages can't see.

PEFT, swapping one adapter at a time, managed 21.9 tokens/s on 40 requests where this engine did 69.2. Its swaps are fast (6 ms); the loss comes from not sharing a batch between adapters. PEFT's mixed-batch option was not measured.

## Against static batching

![Time to first token against Hugging Face static batching](docs/img/latency.png)

Hugging Face still wins on time per token at 2, 4 and 8 requests/s (for example 37 against 47 ms at 4). Its requests wait longer to start, then run undisturbed.

## Where vLLM still wins

vLLM 0.36.0 on the same laptop:

| | Normal mode | Batch-invariant mode |
|---|---|---|
| Different results when one LoRA request is sent 24 times (3 prompts) | 21, 22, 24 | 1, 1, 1 |
| Answers that change with the batch (128 prompts) | 6 | 0 |

The first row confirms the finding of "Same Command, Different Answer" (below), and the second column shows that vLLM's own fix works.

On 384 identical requests this engine was faster (about 1,260 against 660 tokens/s, both with the guarantee). **Don't read that as "faster than vLLM".** A 0.5B model on a 4 GB card without CUDA graphs is close to its worst case. vLLM wins on nearly everything a real service needs: large models, many GPUs, sampling, quantisation, prefix caching, hundreds of architectures, and years of tuning.

## Check it yourself

```bash
python verify.py
```

It needs only Python's standard library, no GPU. It recomputes every number from the raw traces in `results/` and fails if a trace, a hash or a claim was altered.

To check the checks, 11 realistic bugs were planted in copies of the engine: all 11 were caught. Five are visible only by comparing bits, one only by comparing with the right answer. 15 more tests tamper with the evidence itself.

## Run

From Windows, using WSL2 Ubuntu 24.04. Nothing is installed system-wide.

```bash
wsl -d Ubuntu -- bash scripts/bootstrap_wsl.sh
wsl -d Ubuntu -- bash scripts/get_headers.sh
wsl -d Ubuntu -- bash w.sh python scripts/get_model.py
wsl -d Ubuntu -- bash w.sh python -m invariant.server
```

The API follows OpenAI's: `/v1/chat/completions` and `/v1/completions`, with streaming. Adapters are given with `--adapters FOLDER ...` and chosen by `model` name. `--mode` is `invariant` (default), `paged` (faster, no guarantee) or `standard`.

The weights of the 8 trained adapters are not in the repository. `scripts/train_adapters.py` makes them, from the Dolly file of a sibling project; `scripts/make_adapters.py` makes the synthetic ones.

Tests: `bash w.sh bash scripts/test_cpu.sh`, `bash w.sh bash scripts/test_gpu.sh`, and `bash w.sh python scripts/break_engine.py` for the planted bugs.

## Limits

- The guarantee holds for one GPU type, driver, set of library versions and mode.
- Greedy decoding only. One model. Rank-16 adapters only.
- 248 of the 256 adapters are synthetic. They cost the same memory and compute as real ones, but say nothing about quality.
- Speed was measured on a laptop with a 60 W limit.

## Read more

- [docs/LEARNING.md](docs/LEARNING.md): every step in plain language, with interview questions
- [docs/PRD.md](docs/PRD.md): design decisions, what was rejected and why, prior work

## Credits

- [PagedAttention and vLLM](https://arxiv.org/abs/2309.06180), [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) (continuous batching), [S-LoRA](https://arxiv.org/abs/2311.03285) (adapter paging), [Punica](https://arxiv.org/abs/2310.18547) (batched LoRA)
- [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/), Thinking Machines: which operations to fix, and how
- [Same Command, Different Answer](https://openreview.net/forum?id=KqQzNXZ62T), Z. G. Wang, and [Deterministic Split-K for LoRA](https://arxiv.org/abs/2611.10334): the LoRA path as a source of changing answers
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) (Apache 2.0). Prompts and adapter training data: Databricks Dolly-15k (CC BY-SA 3.0)

Built with Claude Code.
