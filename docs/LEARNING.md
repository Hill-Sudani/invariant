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

## Can you explain it?
Close the file and try these aloud:
1. Why (2048 + 1) + 1 gives 2048 in fp16.
2. The difference between deterministic and batch-invariant.
3. The one loop that makes our kernel safe.
4. Why we need an answer key as well as the bit-for-bit test.

**Next: step 6, our own model code and the paged KV cache.**
