# Invariant: PRD

Version 1, 2026-12-29. Status: all 12 nights done. Numbers marked **measured** come from files in `results/` and are checked by `verify.py`. Everything else is a target or an estimate and says so.

## 1. What it is

A serving engine for many LoRA adapters of one small model (Qwen2.5-0.5B-Instruct, fp16) on one 4 GB laptop GPU. It has two modes:

- **Standard mode**: normal fast kernels. A request's output can change depending on what else is in the batch.
- **Invariant mode**: a request's logits are bit-for-bit identical whether it runs alone or beside 63 other requests using other adapters.

**Who would want this:** anyone who needs to compare, audit or replay model outputs: evaluation runs, guardrail decisions, RL rollouts, debugging one tenant's complaint without recreating everyone else's traffic.

### Headline template

> 256 LoRA adapters (8 trained, 248 synthetic) served from one 4 GB laptop GPU. Standard fp16 batching changed X% of greedy outputs. Invariant mode changed 0 of N, at Y% of standard throughput.

This replaces "256 fine-tuned models". Only about 8 will be fine-tuned, so the original wording would be false in the one line everyone reads.

### Not goals

Beating vLLM on speed, multi-GPU, other model families, a public deployment, beam search, quantization. Identical bits on *different* GPUs or library versions is also not claimed.

## 2. What the research found

| Source | What it says | What it means here |
|---|---|---|
| [Same Command, Different Answer](https://neurips.cc/virtual/2026/171257) (Z. G. Wang, [OpenReview](https://openreview.net/forum?id=KqQzNXZ62T)) | In vLLM at concurrency one, the base model gave 1 distinct hash in 24 runs and the LoRA path gave 24. Batch-invariant kernels fixed it at about 3x the cost. | **It exists and the numbers are right, but it is a poster at the SLM-Agents *workshop*, not a main-conference paper.** Cite it that way. I read the abstract only; the PDF is behind a browser check. |
| [Reproducible LoRA Inference Through Deterministic Split-K Reduction](https://arxiv.org/abs/2611.10334) (Nov 2026) | Finds the cause: vLLM's LoRA shrink adds partial sums with atomics in whatever order they finish. A fixed-order kernel makes repeat runs identical at 1.69% average overhead. **But outputs still changed in 39.06% of comparisons when batch size changed.** | The best motivation for this project. Fixing the LoRA kernel gives repeatability, not batch invariance. The authors list the rest as unsolved. |
| [vLLM batch invariance docs](https://docs.vllm.ai/en/latest/features/batch_invariance/) and source (main, 2026-12-29) | Beta mode. Supports compute capability 8.0+, lists Qwen2.5-0.5B-Instruct as tested, and now sums LoRA shrink in 8 fixed chunks. | **vLLM already offers this property.** We must not imply otherwise. |
| vLLM `lora/ops/triton_ops/utils.py` | Default shrink uses split-K 64 for batches under 128 tokens and 8 otherwise. | Stock LoRA has two separate faults: random order (run to run) and a split that depends on batch size. |
| [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (Thinking Machines, 2025) | Names the three operations to fix: RMSNorm, matmul, attention. For attention, fix the split *size*, not the split *count*. | The base recipe for our kernels. |
| [PagedAttention](https://arxiv.org/abs/2309.06180), [Orca](https://www.usenix.org/conference/osdi22/presentation/yu), [S-LoRA](https://arxiv.org/abs/2311.03285), [Punica](https://arxiv.org/abs/2310.18547) | Paged KV, continuous batching, adapter paging, batched LoRA. | All credited. None of these is our idea. |

### What is honestly ours

1. The combination on a 4 GB consumer card, with the adapter pool actually forced to page.
2. Invariance tested through the scheduler: across mixed adapters, preemption, and adapter eviction and reload, not only across batch size.
3. A paging cost model, written down before the measurement.
4. A proof package where anyone can recompute every number.

"First batch-invariant LoRA serving" would be false. "I built and proved it from scratch on a laptop, and measured what it costs" is true.

## 3. Definition of "invariant"

Every request's fp32 logit vector, at every generated token, has the same SHA-256 under all of these:

| Property | What may change | Failure it catches |
|---|---|---|
| I1 repeat | nothing; run it again | atomic adds finishing in random order |
| I2 batch | batch size 1-64 | kernels that switch strategy by shape |
| I3 position | the request's row in the batch | work split unevenly across rows |
| I4 history | prefill vs decode, chunked prefill, preempt and recompute | cached and new tokens summed separately |
| I5 paging | GPU slot, eviction and reload, neighbours' adapters | stale or wrong adapter |

Scope: same GPU, driver, library versions and mode. Greedy decoding first; sampling later with a per-request seed. **I4 is needed, not optional:** preemption by recompute runs tokens through prefill that first ran through decode. If those differ by one bit, invariance breaks exactly when memory is tight.

Invariant does not mean correct. A wrong kernel can be perfectly invariant. So correctness is tested separately, against an fp32 reference with a tolerance.

## 4. Night 1 measurements

All **measured** on the RTX 3050 Laptop, WSL2, torch 2.14.0, Triton 3.8.0. Kernel tests use random data in the model's real shapes. They are not engine results.

| Question | Result | Decision |
|---|---|---|
| Does batch shape change fp16 matmul bits here? | Yes: 1272 of 2016 comparisons, 6 of 7 shapes | the problem is real on this card |
| Does one fixed-tile Triton kernel fix it? | 0 of 2016 | nights 9-10 are feasible |
| Is "never use batch size 1" enough? | No: up to 5 bit patterns remain among batches of 2 or more | custom kernels are justified |
| Does row position matter? | Not in any case tested | always padding to 64 is a valid alternative, so it becomes a baseline |
| Is stock matmul repeatable at a fixed shape? | Yes, in every case tested | I1 and I2 are different problems |
| fp16 or bf16? | argmax matches fp32 at 4090/4096 (fp16) and 4025/4096 (bf16); no overflow in either | fp16 |
| Can WSL2 pin enough RAM? | 5 GB pinned with no error | 256 adapters (4.5 GB) are possible |
| Cost of loading one adapter (17.6 MB) | 3.5 ms median, 5.1 GB/s | see the paging risk below |
| VRAM free to CUDA | 3,441 MB of 4,294 MB | budget below |

Kernel timings were also recorded, but in one short run with clocks not held steady. They are not used for any claim.

### Night 2 measurements

| Question | Result (**measured**) | Decision |
|---|---|---|
| Is our engine correct? | fp32: within 0.0003 of Hugging Face, all 64 texts equal. fp16: within 0.27 alone and 0.29 in a batch of 64; every token change was at a near-tie (margin under 0.03) | build on it |
| Does batching change results in the real model? | alone vs batch of 64: 0 of 4096 logit vectors kept their bits; 4 of 64 texts changed. One fixed batch, 64 prompts, no adapters: a preview, not X% | night 8 does it properly |
| Which KV block size? | 1 to 128 all took 57-58 ms per step, a difference within noise. Waste: 1.7% at 8, 4.6% at 16, 8.3% at 32, 18.2% at 64 | keep 16 for now |

### Night 4 measurements

Same seeded arrivals for both systems, 240 requests per run, base model, standard mode.

| Requests/s | TTFT p50 / p99, ours | TTFT p50 / p99, HF static | TPOT p50, ours / HF | Tokens/s, ours / HF |
|---|---|---|---|---|
| 2 | 91 / 210 ms | 2368 / 4820 ms | 46 / 34 ms | 133 / 133 |
| 4 | 94 / 165 ms | 3745 / 6952 ms | 47 / 37 ms | 256 / 246 |
| 6 | 104 / 212 ms | 6047 / 15252 ms | 54 / 63 ms | 372 / 298 |
| 8 | 146 / 301 ms | 9860 / 21020 ms | 86 / 76 ms | 450 / 312 |

Hugging Face static batching has the better time per token at 2, 4 and 8 requests/s, because nothing interrupts a batch once it starts. Ours is timed over HTTP from a separate process; the baseline has no HTTP cost.

### Night 5 measurements

36 requests (8 synthetic adapters and the base model) against weights merged by PEFT in fp32: within 0.00007 one at a time, 0.00016 mixed in one batch (limit 0.01), and 0.17 in fp16 (limit 0.5). The adapters changed 28 of 32 texts, so the check would notice if they were ignored.

> **Fixed on night 7:** in a quick profile (not checked by `verify.py`), a 64-request step took 49 ms without adapters and 117 ms with 28, because of hundreds of small GPU calls. Joined weight tables and one Triton kernel brought it to 66 ms. This had to come before night 10: a slow standard mode would make the cost of invariance (Y%) look smaller than it is.

### Night 6 measurements

| Question | Result (**measured**) |
|---|---|
| Did the 8 adapters learn their task? | held-out loss (48 examples per task): each beats the base model on its own task; 6 of 8 are the best of the 8 there (creative writing is 4th, open QA 3rd) |
| Do they match PEFT-merged weights in a mixed batch? | within 0.0004 in fp32 (limit 0.01), 0.22 in fp16 (limit 0.5) |
| Can 256 adapters share 28 slots? | 512 requests, 510 loads, all bit-identical to host RAM; 1 of 30 requests rerun alone changed, only at near-ties |

Trained on Dolly's 8 task types, rank 16, 200 steps each. The other 248 adapters are synthetic (random weights, B scaled so each change is 5% of the weight matrix).

### Night 7 measurements

**Prediction, committed before the sweep (`dd1a374`):** at 6 requests/s about 28 requests run at once and need about 20 different adapters (Zipf 1.0), so 20 slots just suffice and 16 do not. Copying (3.3 ms each) keeps the PCIe link busy at most 2% of the time, so slots are the limit, not bandwidth.

| Slots | Zipf | Predicted capacity (bold: below the 6/s offered) | Measured output (tokens/s / 72) | TTFT p50 / p99 |
|---|---|---|---|---|
| 28 | 1.0 | 8.9/s | 5.3/s | 105 / 331 ms |
| 24 | 1.0 | 7.5/s | 5.4/s | 106 / 1022 ms |
| 20 | 1.0 | 6.1/s | 5.3/s | 142 / 1532 ms |
| 16 | 1.0 | **4.7/s** | 4.5/s | 3150 / 6848 ms |
| 12 | 1.0 | **3.4/s** | 3.4/s | 9117 / 20164 ms |
| 8 | 1.0 | **2.1/s** | 2.3/s | 23429 / 46699 ms |
| 28 | 0.0 | 6.4/s | 5.1/s | 242 / 3050 ms |
| 28 | 1.5 | 12.3/s | 5.3/s | 115 / 249 ms |

The knee is where predicted. At 12 slots the capacity is 3.4/s predicted and measured. **The model misses the tail:** it uses averages, so it does not foresee p99 already rising to 1-3 s where the average still fits. The measured column shows capacity only where a queue builds; elsewhere it is just the traffic offered.

**PEFT, swapping one adapter at a time** (40 requests at 1/s): 22 tokens/s against our 69, and TTFT p50 42 s against 107 ms. A swap takes only 6 ms; the cost is that requests with different adapters can't share a batch (mean batch 1.33). PEFT is overloaded even at this rate, so its TTFT grows with the length of the test. PEFT's mixed-batch option was not measured.

### Nights 8-10 measurements

512 prompts, 64 greedy tokens each, the 8 trained adapters plus the base model, compared with the same request alone in the same mode.

| Run | Standard: answers changed (95% interval) | Invariant: answers changed | Invariant: logit vectors that differ |
|---|---|---|---|
| Poisson traffic, 8/s | 25 = 4.9% (3.3-7.1) | 0 | 0 of 32,768 |
| Batches of 64 | 22 = 4.3% (2.9-6.4) | 0 | 0 of 32,768 |
| Batches of 8 | 27 = 5.3% (3.6-7.6) | 0 | 0 of 32,768 |
| Stress (256 prompts, 49 preemptions, adapters evicted) | not run | 0 | 0 of 16,384 |
| Alone again (64 prompts) | 0 | 0 | 0 of 4,096 |

In standard mode all 512 requests had at least one changed logit; only near-ties become different words. An answer counts as changed up to its end marker. Longer answers would change more often.

**Padding every decode to 64 rows also works, under conditions:** alone with dummies and among real neighbours, 8,192 of 8,192 vectors matched (128 prompts). It needs every decode step full and every prompt read whole in its own step, so no mixing, chunking or recompute.

**Correctness of invariant mode** against Hugging Face fp32: largest logit error 0.0006 (fp32), 0.21 (fp16).

**Cost: 93.0% of the throughput of the fastest mode without the guarantee** (saturated, 28 adapters, two runs each: 986 and 976 against 1020 and 1090 tokens/s). That mode, `paged`, uses our attention and norm kernels with PyTorch's matmuls. Against our original standard mode (494 and 500) invariant mode is about twice as fast, which says that mode's attention is slow, not that invariance is free. Decode steps cost the same (38 against 37 ms at 64 rows); a 500-token prompt costs 82 against 57 ms.

Not done: re-sweeping the KV block size with the in-place attention.

### Night 11 measurements

**Injected bugs: 11 of 11 caught.** Four by both checks; split-K, chunk edges, merge order, stale LRU entry and wrong position after preemption only by comparing bits; the missing LoRA scale only by comparing with the reference; evicting an adapter in use crashes. The position bug was missed until the test really preempted.

**vLLM 0.36.0 on this laptop** (fp16, eager mode, prefix caching off):

| | Normal mode | Batch-invariant mode |
|---|---|---|
| Distinct results in 24 repeats, base model (3 prompts) | 1, 1, 1 | 1, 1, 1 |
| Distinct results in 24 repeats, with an adapter | 21, 22, 24 | 1, 1, 1 |
| Answers changed, alone against batched (128 prompts) | 6 = 4.7% (2.2-9.8) | 0 |
| Tokens/s, 384 requests, 3 runs | 715-738 | 657-669 |
| Our engine, same requests: `paged` / invariant | 1356-1437 | 1251-1270 |

This confirms the paper's finding and that vLLM's own fix works. A result here is token ids plus the chosen tokens' log-probabilities, since vLLM does not return all logits. The speed comparison is close to a worst case for vLLM (0.5B model, 4 GB card, no CUDA graphs, 12,288 KV tokens in invariant mode) and must not be quoted as "faster than vLLM".

## 5. Architecture

```
client --SSE--> FastAPI --> queue --> scheduler --> model runner --> sampler --> stream
                                        |  |             |
                             KV block manager      kernels: standard | invariant
                                        |
                              adapter pool (GPU slots) <--PCIe-- pinned host RAM (256)
```

One engine thread owns the GPU. The API talks to it only through queues, so there are no locks around GPU state.

### VRAM budget (decimal MB)

| Item | MB | Basis |
|---|---|---|
| Weights, fp16 | ~990 | 494 M parameters x 2 bytes |
| KV cache | 1,000 | 12,288 bytes per token = 24 layers x 2 x 2 heads x 64 x 2 bytes, so ~81,000 tokens |
| Adapter pool | 493 | 28 slots x 17.6 MB |
| Activations, scratch, allocator slack | ~600 | estimate |
| Left over | ~350 | safety margin |

Adapter size checked by hand: rank 16 on all 7 linear layers is 366,592 parameters per layer, x 24 layers x 2 bytes = **17.6 MB**.

## 6. Design decisions and why

| # | Decision | Why | Rejected option |
|---|---|---|---|
| D1 | Own model code, loading HF weights | need control over every reduction and the KV layout | patching HF or vLLM: hard to explain, and it isn't your engine |
| D2 | Instruct version of the model | vLLM lists this exact model as tested in its invariant mode, so a comparison is fair; chat works. Same shapes as base | base model |
| D3 | fp16 | closer to fp32 than bf16 here (measured) and no overflow seen | bf16 |
| D4 | KV blocks of 16 tokens, provisional | the sweep showed no speed difference, because standard mode copies each request's KV into one dense tensor before attention. On waste alone 8 is slightly better; 16 halves the table length. Re-sweep with the night 10 kernel, which reads blocks directly | one contiguous buffer per request: wastes the reserved tail |
| D5 | Preempt by recompute | simple, and the prefix is short; swapping competes with adapters for the same PCIe link | swap KV to host |
| D6 | Cap distinct adapters per step at the slot count (28) | a step cannot run an adapter that isn't loaded. **So a 64-request batch can mix at most 28 adapters, not 64** | unlimited mixing |
| D7 | Fixed-size adapter slots, LRU, pinned while in use, prefetch from the queue | equal sizes mean no fragmentation; pinning stops evicting an adapter mid-step | variable allocation |
| D8 | One tile configuration for all batch sizes, no split-K on base matmuls | each output element is summed in the same order at any batch size | tuned per shape: faster but changes bits |
| D9 | LoRA shrink in fixed K chunks, added in fixed order | keeps some parallelism; same approach as vLLM and arXiv 2611.10334 | atomics (random order) |
| D10 | Attention split into fixed-*size* KV chunks at absolute positions; write new KV before attending | token 1000 sums the same chunks whether 0 or 999 tokens were cached. Gives I4 | fixed *count* of splits: chunk edges move as the sequence grows |
| D11 | Round base and LoRA to fp16 separately, then add (**changed on night 9**) | adding two numbers has no order to vary, so it is invariant, and all modes share one LoRA kernel | the first plan, sum in fp32 and round once: more accurate, not needed for the guarantee |
| D23 | Measure the cost against the fastest mode we can build without the guarantee | a slow baseline first gave 197% and then 110%; the fair one gives 93% | quoting the number against standard mode |
| D12 | Hash logits, not text | text can match by luck while logits differ | compare strings |
| D13 | Raw traces plus SHA-256 manifest; claims in `claims.json` | a claim that doesn't match its trace fails `verify.py` | numbers typed into the README |
| D14 | Hard cap on GPU memory | your QLoRA project showed Windows silently paging VRAM to RAM, a 41x slowdown. A real out-of-memory error is better | trusting the driver |
| D15 | One engine thread owns the GPU; asyncio handles clients; queues between them | a slow client can't stall a step, and GPU state needs no locks | locks around a shared engine |
| D16 | Standard-mode attention runs decodes and prompts in separate groups | padding every decode to the longest prompt made a step with a 500-token prompt take 333 ms at 64 running requests; grouped it takes 104 ms. Slightly slower with one request running | one padded rectangle |
| D17 | Tables with the same input are joined (4 matmuls per layer, not 7); LoRA rows are sorted by adapter into tiles of 16 and one Triton kernel serves all of them | 66 ms per step against 117 for the best PyTorch version, 64 requests with 28 adapters | a padded lane per adapter (117 ms), copying A and B per row (176 ms) |
| D18 | Refuse adapters with DoRA, rsLoRA, trained biases, per-layer ranks or another rank | loading them partly would give wrong answers silently | best effort |
| D19 | A request pins its adapter from admission until it stops running | an adapter can't be evicted mid-answer, and distinct running adapters never exceed the slots | pin per step |
| D20 | Strict arrival order even when every slot is pinned | no starvation; the cost is measured on night 7 | let requests with loaded adapters overtake |
| D21 | Adapter copies on their own CUDA stream, with events | copies overlap with computing; a step waits only for slots it uses | copies in the main stream |
| D22 | Host adapters pinned in groups of 61 | PyTorch rounds pinned allocations up to a power of two; 61 adapters are 1023.7 MiB, so almost nothing is wasted | one 4.5 GB piece: asks for 8 GB and fails |

## 7. Experiments

**Baselines:** Hugging Face static batching; PEFT adapter swapping; our standard mode; **our standard kernels always padded to 64 rows** (the cheap way to get I2, so invariant mode must be compared with it).

**Load:** Poisson arrivals, Zipf adapter popularity, fixed seeds. Report TTFT, TPOT, p50, p99, throughput.

**Divergence (X%):** same prompt alone vs in mixed batches. At least 512 prompts with a 95% interval; 64 prompts would give about +/-12 points. Report both "any logit differs" and "text differs", because the first will be much larger.

**Paging model, written before measuring:** `added TTFT = misses ahead of the request x 17.6 MB / measured bandwidth`. Two possible knees: (a) distinct active adapters exceed 28 slots, (b) loading time per step exceeds compute time per step.
> **Risk:** at 3.5 ms per load, one miss may be small next to a decode step (guess: 15-30 ms). The honest result may be "paging barely hurts p99 until the pool thrashes". That is still a result. We don't tune the setup to manufacture a knee.

**vLLM reproduction (done on the 3050, not on Kaggle):** the effect shows on this laptop, and the T4 (compute capability 7.5) is below the 8.0 that vLLM's invariant mode requires. Results under "Night 11 measurements".

## 8. verify.py

Runs without a GPU, from stored traces. Working now: manifest hashes, reference completeness, precision counts, kernel probe counts, engine correctness, load runs, serving metrics against Hugging Face, and `--live` (re-runs reference prompts and compares bits). It also covers adapters vs merged weights, held-out loss, paging, the PEFT baseline, the paging model, divergence, invariance and its cost. Pending checks print PENDING and never count as passes.

Fifteen tampering tests pass now, including changing a trace *and* fixing its hash. Eleven engine bugs are injected into copies of the source by `scripts/break_engine.py`; `verify.py` checks that every one was caught and that the clean copy passed while preempting and evicting.

## 9. Schedule and gates

| Night | Work | Done when |
|---|---|---|
| 1 (done) | environment, references, trace format, verify skeleton, kernel go/no-go | all of section 4 |
| 2 (done) | own model code, paged KV | logits within tolerance of fp32; tokens match except at near-ties |
| 3 (done) | scheduler, recompute preemption, load generator | no lost or duplicated tokens under forced preemption |
| 4 (done) | API, metrics, HF baseline | first latency vs throughput curve |
| 5 (done) | mixed-adapter LoRA | matches merged fp32 weights |
| 6 (done) | 8 real adapters, 248 synthetic, LRU pool | 256 servable |
| 7 (done) | PEFT baseline, Zipf sweep, paging model | prediction vs measurement |
| 8 (done) | divergence study | X% with an interval |
| 9 (done) | invariant RMSNorm, matmul, LoRA | kernel-level hashes match |
| 10 (done) | invariant attention, I1-I5, cost | 0 of N, and Y% |
| 11 (done) | injected bugs, vLLM on the 3050 | every bug caught |
| 12 (done) | README, plots | ready to show |

**Cut lines:** nights 9-10 slip: ship invariance for the LoRA path only, and say that it does *not* give invariant outputs, since arXiv 2611.10334 shows LoRA-only is not enough. Night 6 slips: 64 adapters, smaller pool.

**Training note:** the QLoRA repo's local script targets GPT-2 and its Qwen code is a Colab notebook, so night 6 needs a small training script for the 0.5B model.

## 10. Risks

| Risk | State | Plan |
|---|---|---|
| Host RAM: 16 GB total, 1.7 GB was free, 256 adapters need 4.5 GB | fits in the 8 GB WSL cap; at least 1.7 GB stayed free in the paging run | close apps for runs, or use 128 |
| WSL memory: a script that kept all logits in RAM was killed at 7.5 GB and left the VM crashing | fixed | stream comparisons, cap WSL at 8 GB with 8 GB swap, reject timed runs that swapped |
| Kernel launch overhead dominates small batches | likely | fuse Q, K, V shrink; report cost by batch size, not one number |
| 60 W cap and heat skew timings | managed | log temperature and clocks in every trace, alternate the run order |
| Someone says "vLLM already does this" | certain | agree, then show section 2 |

## 11. Interview questions to be ready for

1. **Why does batch size change the answer?** Float addition isn't associative. Libraries choose a different summing strategy for different shapes, so the rounding differs.
2. **What's the difference between deterministic and batch-invariant?** Deterministic: same shapes, same bits. Invariant: same bits even when the shapes change. On this GPU stock matmul passed the first and failed the second.
3. **Isn't `torch.use_deterministic_algorithms` enough?** No, it only covers the first kind.
4. **Why not just pad every batch to 64?** It works for matmul here. It wastes compute at low load and doesn't handle prefill lengths or attention history. We measure it.
5. **What is split-K, and why is it worse for LoRA?** It splits one dot product across thread blocks. LoRA shrink outputs only 16 columns, so there's little other parallelism and libraries lean on split-K.
6. **Why fixed-size attention chunks, not a fixed count?** With a fixed count, chunk edges move as the sequence grows, so the order changes.
7. **Why does preemption threaten invariance?** Recompute sends decoded tokens through prefill. Both paths must give the same bits.
8. **How big is the KV cache per token?** 12,288 bytes. Derive it.
9. **Why page it, and why that block size?** Same reasons as virtual memory. Show the sweep.
10. **Why not merge adapters into the weights?** Each merged copy is ~1 GB, and one batch couldn't mix adapters.
11. **How big is an adapter?** Derive 17.6 MB.
12. **What if a batch needs more adapters than slots?** It can't run. The scheduler caps it at 28.
13. **How many adapters are real?** About 8. Synthetic ones cost the same bytes and FLOPs but say nothing about quality.
14. **What did invariance cost, and where?** 7% throughput against the fastest mode without it. All of it in long prompts (82 against 57 ms for 500 tokens), none in decode steps.
15. **How do you know it isn't consistently wrong?** Separate fp32 correctness test.
16. **Doesn't vLLM do this?** Yes, in beta. Explain what you built, what you measured, and where vLLM wins.
17. **Why fp16 when bf16 has more range?** Measured: closer to fp32 on this model, no overflow.
18. **What isn't guaranteed?** Other GPUs, drivers or library versions.
19. **How much of this did you write?** Built with Claude Code. Be ready to draw any part from memory.
