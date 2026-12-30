# Learning Invariant, step by step

One section per step, added when the step is finished. Read it top to bottom; each step builds on the one before. The [PRD](PRD.md) holds the full plan. This file explains it.

**Words used throughout**

| Word | Meaning |
|---|---|
| Logits | The model's raw scores, one per possible next token. The highest score wins. |
| Batch | Several requests run through the GPU together, because that is much faster. |
| LoRA adapter | A small add-on (17.6 MB) that gives the shared base model (~1 GB) a specialty. |
| fp32 / fp16 | Numbers stored in 32 or 16 bits. fp16 is smaller and faster but rounds more. |
| Kernel | A function that runs on the GPU. |
| Hash (SHA-256) | A fingerprint of some bytes. Change one bit and the fingerprint changes completely. |

---

## Step 1: Research. What problem are we solving?

### What was done and why
I checked the claims behind the project before building on them. Some were off, and it's better to find that now than in an interview.

### The core idea
Ask a model the same question twice and you expect the same answer. In a server you may not get it, because **your request shares the GPU with strangers, and the size of that crowd changes the rounding.**

Computers round after every addition, so the order of additions matters. A real fp16 example:

```
(2048 + 1) + 1  =  2048      each lone 1 is too small to register, so it is rounded away
2048 + (1 + 1)  =  2050      add the small ones first and they survive
```

**Analogy:** counting a jar of coins with a scale that only shows whole grams. Weigh tiny coins one at a time and each reads 0. Weigh them together and they count. Same coins, different total.

A tiny difference usually does nothing. Sometimes two tokens are almost tied, the winner flips, and everything after it changes:

```
batch of 1:   "The answer is"  -> "7" 5.001   "8" 5.000   -> 7 ...
batch of 64:  "The answer is"  -> "7" 5.000   "8" 5.001   -> 8 ...
```
(The scores are made up to show the idea.)

### Two problems that look like one

```
                         same batch, run twice     different batch size
stock LoRA in vLLM       can differ                can differ
fixed-order LoRA only    same                      can still differ    <- 39% did, in a Nov 2026 paper
invariant mode (ours)    same                      same                <- the goal, not proven yet
```

- **Deterministic** = same crowd, same answer.
- **Batch-invariant** = same answer whatever the crowd.

### What the research changed
- The motivating paper is a **workshop poster**, not a main NeurIPS paper.
- **vLLM already has an invariant mode**, so we never say "first".
- Only about 8 adapters will be trained, so we say "256 LoRA adapters (8 trained, 248 synthetic)".

### Read
[PRD.md](PRD.md) sections 1 to 3.

### Interview questions
1. **Why does batch size change the answer?** Float addition depends on order, and GPU libraries choose a different order for different batch sizes.
2. **Deterministic vs batch-invariant?** The first fixes the result for one batch shape. The second fixes it across all of them.
3. **vLLM has this. Why build it?** To understand and prove it from scratch, and to measure its cost with adapter paging on a 4 GB card. vLLM is faster and supports far more.

---

## Step 2: Setting up the workshop

### What was done and why
We need Triton, a tool for writing GPU kernels in Python-like code, and it works best on Linux. So the project runs in WSL2, a Linux system inside Windows.

```
Windows
 ├── D:\Documents\invariant        code, model, Python packages
 └── WSL2 Ubuntu  ── reads D: through a bridge (slow for many small files)
        └── PyTorch + Triton ──> RTX 3050
```

**Analogy:** bringing your own toolbox to a shared garage instead of bolting tools to its walls. Delete the project folder and almost everything goes with it. (A few small caches stay in the Ubuntu home folder.)

### Choices
| Choice | Why | Rejected |
|---|---|---|
| Packages inside the project | nothing installed system-wide without asking you | system install |
| C compiler from a pip package (`ziglang`) | Triton needs one, and Ubuntu had none | `apt install gcc`, a system install |
| Exact versions pinned | other versions may round differently | "latest" |

### Read
1. `w.sh`: runs any command with the right settings.
2. `scripts/bootstrap_wsl.sh`: builds the environment.

### Results
It works, but starting a script can take minutes because of the bridge. Moving Ubuntu to D: is your decision and is still open.

### Interview questions
1. **Why pin versions?** The promise is identical bits. A new library version can add in a different order.
2. **Would another GPU give the same bits?** Not promised. The claim covers one GPU, driver and set of versions.

---

## Step 3: The make-or-break experiment

### What was done and why
Before spending eleven more nights, I tested whether the problem happens on your card and whether the fix works.

**The test:** take one row of numbers. Multiply it alone, then hidden among other rows in batches of up to 256. Compare its result bit for bit.

### The core idea
Most of a language model's work is matrix multiplication, and each output number is a long sum. To go faster, a library may cut that sum up differently depending on batch size:

```
Library (free to change its plan):
  small batch:   [a+b+c+d] + [e+f+g+h]          one way of splitting
  big batch:     a+b+c+d+e+f+g+h                another way, so different rounding

Our kernel (one plan for every size):
  any batch:     chunk 1, then chunk 2, then chunk 3 ...    always this order
```

**Analogy:** a kitchen that changes the recipe when it gets busy, against one that follows the same recipe card for 1 plate or 64. The second can be slower. Its dish never changes.

### Results

| | Row changed |
|---|---|
| Stock PyTorch | 1272 of 2016 comparisons |
| Our fixed kernel | **0 of 2016** |

These used random numbers in the model's real shapes. They show the approach works; they don't yet prove anything about a full engine.

**The suspicious part.** In several shapes stock PyTorch failed 280 of 288 times, and the 8 that passed were all batch size 1, which is the size we compare against. Perhaps only size 1 was odd, and "never use size 1" would be enough. I checked: up to 5 different bit patterns remained among the larger batches. So the kernel is needed.

### Choices
| Choice | Why | Rejected |
|---|---|---|
| Same tile size for every batch | keeps the order of additions fixed | tuning per size: faster, but changes bits |
| Add up in fp32, store in fp16 | less rounding along the way | fp16 throughout |
| Always padding to 64 rows | also looks valid, so we'll **measure it as a rival** | ignoring it |

### Read
1. `probes/gemm_invariance.py`: `_gemm` is the kernel. Find the loop `for k0 in range(0, K, BK)`. That loop *is* the fixed order.
2. `main()` in the same file: how a row is hidden in a batch and compared.
3. `probes/hash_classes.py`: the follow-up check.

### Interview questions
1. **What is split-K?** Cutting one long sum across several GPU workers and adding their partial results. Fast, but the result depends on the cuts and on the order they are joined.
2. **How does your kernel avoid the problem?** One tile size and one loop order for every batch size.
3. **Why not pad every batch to 64?** It wastes work when few requests are active, and it doesn't solve attention, where the sequence length changes too. We'll measure it.
4. **What did you do when a result looked odd?** Tell the 280 of 288 story.

---

## Step 4: The answer key

### What was done and why
"Always the same" isn't the same as "right". A broken clock is perfectly consistent. So we need two separate tests:

```
Is it CORRECT?      engine  vs  fp32 answer key     close enough, within a tolerance
Is it INVARIANT?    engine  vs  itself              every bit equal
```

I ran 64 varied prompts through Hugging Face's trusted implementation in fp32, one at a time, 64 tokens each. The tokens, fingerprints and winning margins are saved.

### The core idea: margins
The **margin** is how far the top score is ahead of second place. A big margin can't flip from a rounding error; a tiny one can. When our engine disagrees with the key, the margin helps tell a harmless near-tie from a real bug.

### Results: fp16 or bf16?
Both use 16 bits. bf16 covers a wider range of sizes, fp16 keeps finer detail.

| | Same top token as fp32 |
|---|---|
| **fp16** | **4090 of 4096** |
| bf16 | 4025 of 4096 |

The danger with fp16 is overflow, where a number gets too big to store. None appeared, so fp16 it is.

### Read
`scripts/make_reference.py`: `greedy()` makes the key. `forced()` compares fp16 and bf16 fairly by feeding both the same tokens, so one early difference can't snowball.

### Interview questions
1. **How do you know it isn't consistently wrong?** Correctness is tested separately, against fp32.
2. **Why fp16 over bf16?** I measured both. fp16 was closer on this model and didn't overflow.
3. **Why feed both the same tokens?** Otherwise one flip changes every later input, and you would be comparing two different conversations.

---

## Step 5: verify.py, the lie detector

### What was done and why
Every number we publish must be recomputable from raw data by someone who doesn't trust us.

```
experiment ──> raw trace ──> fingerprint saved in MANIFEST.json
                  │                      │
                  └──────> verify.py <───┘ <── claims.json (the numbers we quote)
                              │
                  recompute, compare  ──> PASS / FAIL / PENDING
```

**Analogy:** keeping the receipts, not just the total. The fingerprint shows a receipt was edited. Recomputing shows the total was wrong.

### Why two layers?
A careful cheat could edit a trace *and* update its fingerprint. The fingerprint check then passes, but the recomputed number no longer matches the claim. A test does exactly this, and it gets caught. Someone who changed the trace, the fingerprint *and* the claim would still get past the stored data. That's why `--live` re-runs part of the work on the GPU.

### Results
- All 4 checks that have data pass. The other 4 say PENDING, which never counts as a pass.
- 6 kinds of tampering tried, 6 caught.
- The live re-run matched 256 logit vectors bit for bit.

### Read
1. `invariant/trace.py`: `Trace`, then `register`, then `load`.
2. `verify.py`: start with `precision()`, the clearest example.
3. `tests/test_verify_catches.py`: each test breaks something on purpose.

### Interview questions
1. **Why hash logits instead of text?** Text can match by luck while the numbers underneath differ.
2. **How do you test a test?** Break something on purpose and check that it notices.
3. **What can verify.py not catch?** A consistent forgery of trace, hash and claim together, except where `--live` re-runs the work.

---

## Step 6: Our own model code and the paged KV cache

### What was done and why
Until now we borrowed Hugging Face's code. To control how every sum is done, we need our own. So I wrote the Qwen2.5 forward pass and the memory system it runs on.

### The core idea: the KV cache
To write the next word, the model looks back at every earlier word. Recomputing them each time would be wasteful, so it keeps notes on each one: a **K**ey and a **V**alue. For this model that is 12,288 bytes per token.

The trouble is that you don't know how long an answer will be. Reserve the maximum for everyone and most of it sits empty. The fix is what an operating system does with memory: hand out small fixed-size **blocks** when needed.

```
Request A sees:   positions 0-15   16-31    32-47        (looks continuous)
                       |             |         |
A's block table:     [ 7,           2,        9 ]
                       |             |         |
GPU memory:   [0][1][2:A][3:B][4][5:B][6][7:A][8][9:A]   (scattered anywhere)
```

To find position 20 with blocks of 16: `20 // 16 = 1`, so table entry 1, which is block 2. `20 % 16 = 4`, so slot 4 in it.

**Analogy:** a hotel for a tour group. You don't need rooms side by side. You need a list saying which rooms are yours.

### Prefill and decode
- **Prefill:** read the whole prompt at once. Many tokens, one step.
- **Decode:** write the answer one token per step.

All requests' tokens are packed into one flat list, so both kinds can share a step. Only attention needs to know whose token is whose, and a **mask** hides everything a token must not see.

### Results

| Test | Biggest logit difference from fp32 Hugging Face | Limit, set beforehand |
|---|---|---|
| Our code in fp32 | 0.00018 | 0.01 |
| fp16, one at a time | 0.23 | 0.5 |
| fp16, 64 at once | 0.30 | 0.5 |

fp32 is the sharp test. Rounding noise is tiny there, so a real bug would stand out.

**A first look at the problem.** The same 64 prompts, alone and then in one batch: **0 of 4096 logit vectors had the same bits, and 7 of 64 answers changed.** Both versions are "correct" within tolerance. That is why correct and invariant need separate tests. This is a preview; night 8 measures it properly.

**A result that wasn't exciting.** I expected block size to affect speed. It didn't: 56-57 ms per step for every size. Our standard attention first copies each request's blocks into one tidy tensor, so the layout stops mattering. Only waste changed (4.6% at 16, 18.2% at 64). We keep 16 for now and test again when the new attention kernel reads blocks directly.

### What went wrong
My checking script kept every logit in memory, reached 7.5 GB, and Linux killed it. That left WSL's virtual machine crashing until it was fully restarted. The fix was to compare one step at a time and keep only the summary. `verify.py` refused the half-finished results, which is its job.

### Choices
| Choice | Why | Rejected |
|---|---|---|
| Blocks handed out on demand | under one block wasted per request | reserving the maximum length |
| Reserving is all-or-nothing | a failed request can't leave a half-changed table | taking blocks until they run out |
| Write new K and V first, then read everything from the cache | old and new tokens are treated the same way, which invariance needs later | handling cached and new tokens separately |
| Shuffle the free blocks in tests | neighbours in a request are not neighbours in memory, so table bugs can't hide | testing on a fresh, tidy cache |

### Read, in this order
1. `invariant/kv.py`: all of it. It's short and has no GPU code. `slots()` is the block-table formula.
2. `invariant/model.py`: `build_batch()`, then `step()`, then `attention()`.
3. `tests/test_engine_gpu.py`: `planted()` has four deliberate bugs, all caught.

### Interview questions
1. **Why page the KV cache?** Answer lengths are unknown. Blocks on demand waste less than one block per request, and any free block will do.
2. **How do you find token p?** `table[p // block] * block + p % block`.
3. **How did you pick the block size?** I swept 1 to 128. Speed didn't change in this design, so waste decides for now. I re-test when the kernel changes.
4. **How do you know your model code is right?** In fp32 it is within 0.00018 of Hugging Face on 64 prompts, and four planted bugs each fail that kind of test.
5. **Why does fp16 disagree with fp32 on some answers?** Rounding flips near-ties. Every flip was where the top two scores were within 0.03.

---

## Step 7: The scheduler (continuous batching)

### What was done and why
Real users arrive at random moments and want answers of different lengths. The scheduler decides, before every single step, who runs.

### The core idea
**Static batching** waits for a group, runs it, and everyone waits for the slowest. **Continuous batching** lets people get on and off at every stop.

```
Static:                          Continuous:
A ████                           A ████
B ██████████                     B ██████████
C ███.......  (seat empty)       C ███D███████      D takes C's place at once
D           ███████              E     █████
   D waits for B to finish
```

**Analogy:** a shuttle that leaves only when the whole group is done, against a moving walkway.

### One idea carries the file
A request is just a list of tokens, plus a count of how many are cached.

```
tokens:  [ prompt ............ | generated ... ]
cached:  [#############]                            feed what is not cached yet

many uncached  -> prefill
one uncached   -> decode
back to zero   -> recompute after preemption
```

All three are the same operation. There is no special recovery code, so there is none to get wrong.

### Each step, in order
1. **Decodes first**, oldest first. A stream that has started shouldn't stall.
2. **Continue** half-loaded prompts, in chunks.
3. **Admit** new requests in arrival order, if the whole prompt fits.

A step is capped at 1024 tokens, so one long prompt can't freeze everyone.

### When memory runs out: preemption
The **newest** request is pushed out: its KV is deleted, its generated words are kept, and it goes to the front of the queue to be recomputed. Newest, because it has the least work to lose. The oldest is never pushed out, so someone always finishes.

### Results (base model, standard mode, 120 requests per run)

| Requests per second | TTFT p50 | TTFT p99 | TPOT p50 | Tokens per second |
|---|---|---|---|---|
| 1 | 63 ms | 144 ms | 40 ms | 80 |
| 2 | 64 ms | 143 ms | 40 ms | 151 |
| 4 | 76 ms | 190 ms | 47 ms | 283 |
| 8 | 180 ms | 1373 ms | 103 ms | 416 |
| 4, small KV cache | 1276 ms | 3793 ms | 44 ms | 257 |

- **TTFT** = time to first token, how long you stare at a blank screen. **TPOT** = time per token after that.
- **p50** is the typical request; **p99** is close to the worst. With 120 requests, p99 is the second slowest, so treat it as rough.
- At 8 per second it hits the 64-request limit and a queue forms. p99 jumps long before p50 looks bad. That is why people watch p99.
- The small-cache run preempted only once. The admission rule makes requests **wait** instead of letting them in and throwing them out.

### Choices
| Choice | Why | Rejected |
|---|---|---|
| Recompute after preemption | simple, no second memory system | copying KV to host RAM, which would compete with adapters for the same PCIe link |
| Admit only if the whole prompt fits | avoids admitting someone just to evict them | admit greedily |
| Refuse impossible requests at the door | they would be preempted forever | fail later |
| Load that never waits for the server | a slow server must build a queue. Waiting politely would hide the slowness | send the next request after the last one finishes |

### How it was tested
A **fake model** stores token ids in the KV slots and predicts from what it reads back. If the scheduler loses, repeats or misplaces one token, the output changes. It runs 48 random traffic patterns in seconds, plus three planted bugs, all caught. The real model is also squeezed into a tiny cache and must still give the reference answers.

### Read, in this order
1. `invariant/scheduler.py`: the comment at the top, then `plan()` and its three numbered parts, then `commit()`.
2. `invariant/load.py`: `drive()`.
3. `tests/test_scheduler.py`: `FakeModel` and `simulate()`.

### Interview questions
1. **Static vs continuous batching?** Static waits for the slowest member. Continuous fills a free place at the next step. (Orca introduced it.)
2. **Who do you preempt, and why?** The newest. Least work lost, and the oldest always finishes, so there's no livelock.
3. **What happens to words already sent to the user?** They're kept. Only the KV cache is rebuilt.
4. **Why does preemption matter for invariance?** Recompute feeds in one go tokens that first went one at a time. Other shapes mean other rounding, unless the kernels are invariant.
5. **What is an open-loop load test?** Arrivals follow a fixed schedule whatever the server does. Otherwise a slow server gets less traffic and looks better than it is.

---

## Can you explain it?
Close the file and try these aloud:
1. Why (2048 + 1) + 1 gives 2048 in fp16.
2. The difference between deterministic and batch-invariant.
3. The one loop that makes our kernel safe.
4. Why we need an answer key as well as the bit-for-bit test.
5. Where position 20 lives if the block table is [7, 2, 9] and blocks hold 16 tokens.

**Next: step 8, the streaming API and the Hugging Face baseline.**
