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
3. **vLLM has this. Why build it?** To understand and prove it from scratch, and to measure its cost with adapter paging on a 4 GB card. vLLM supports far more and is built for far bigger models and loads.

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
| Our code in fp32 | 0.0003 | 0.01 |
| fp16, one at a time | 0.27 | 0.5 |
| fp16, 64 at once | 0.29 | 0.5 |

fp32 is the sharp test. Rounding noise is tiny there, so a real bug would stand out.

**A first look at the problem.** The same 64 prompts, alone and then in one batch: **0 of 4096 logit vectors had the same bits, and 4 of 64 answers changed.** Both versions are "correct" within tolerance. That is why correct and invariant need separate tests. This is a preview; night 8 measures it properly. (Before the faster kernels of step 9 it was 7 of 64. Different kernels, different rounding, different answers: that is the whole problem.)

**A result that wasn't exciting.** I expected block size to affect speed. It didn't: 57-58 ms per step for every size. Our standard attention first copies each request's blocks into one tidy tensor, so the layout stops mattering. Only waste changed (4.6% at 16, 18.2% at 64). We keep 16 for now and test again when the new attention kernel reads blocks directly.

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
4. **How do you know your model code is right?** In fp32 it is within 0.0003 of Hugging Face on 64 prompts, and four planted bugs each fail that kind of test.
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
| 4 | 72 ms | 178 ms | 44 ms | 278 |
| 8 | 105 ms | 242 ms | 71 ms | 449 |
| 4, small KV cache | 993 ms | 3558 ms | 44 ms | 266 |

These were measured again after the speed-ups in steps 8 and 9.

- **TTFT** = time to first token, how long you stare at a blank screen. **TPOT** = time per token after that.
- **p50** is the typical request; **p99** is close to the worst. With 120 requests, p99 is the second slowest, so treat it as rough.
- Look at the small-cache row: a typical request waits 1.0 s, but an unlucky one waits 3.6 s. That is why people watch p99.
- The small-cache run preempted nobody. The admission rule makes requests **wait** instead of letting them in and throwing them out.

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

## Step 8: The streaming API and the first baseline

### What was done and why
The engine was only a Python object. Now it is a web server that speaks the same format as OpenAI's API and sends each word as soon as it exists. Then I gave the same traffic to Hugging Face with static batching, so our numbers have something to stand next to.

### The core idea: two threads and queues
```
many clients <--> [ asyncio thread ]  --inbox-->  [ engine thread ] <--> GPU
                    slow networks     <--tokens--   one step at a time
                                     (one queue per request)
```

A slow client must never make the GPU wait. So one thread talks to the network, another is the only one that touches the GPU, and they pass messages through queues.

**Analogy:** a restaurant. Waiters talk to guests, one cook works the stove, and order slips go through the hatch. A guest who reads the menu slowly doesn't stop the cook.

Tokens travel as **server-sent events (SSE)**: one long HTTP response, with a line starting `data: ` for each token.

### Three details that are easy to get wrong
- **Half a character.** An emoji can take several tokens. The server holds the text back until the character is complete.
- **A client that leaves.** Its request is cancelled and its KV blocks are freed.
- **A crashed engine.** Clients get an error at once instead of waiting forever.

### What went wrong: one long prompt slowed everyone
The first benchmark had a p99 TTFT of **6.8 seconds** at 8 requests per second. The cause was padding. Attention ran on one rectangle, as wide as the largest number of new tokens any request had that step:

```
Before: 60 decodes + one 500-token prompt     After: two rectangles
decode  [x.................................]   decode  [x]
decode  [x.................................]   decode  [x]
prompt  [xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx]   prompt  [xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx]
         x = useful, . = wasted
```

Now decodes run together, and prompts run in groups of up to four of similar length.

| Requests already running | Step with a 500-token prompt, before | After |
|---|---|---|
| 1 | 60 ms | 68 ms |
| 8 | 88 ms | 63 ms |
| 32 | 198 ms | 89 ms |
| 64 | 333 ms | 104 ms |

It costs a little when only one request is running, because there are more GPU calls. This table and the 6.8 seconds come from a quick profile and an older version of the code, so `verify.py` does not check them. Everything in the next table is checked.

### Results (240 requests per run, base model, standard mode)

| Requests per second | System | TTFT p50 | TTFT p99 | TPOT p50 | Tokens per second |
|---|---|---|---|---|---|
| 2 | ours | 91 ms | 210 ms | 46 ms | 133 |
| 2 | Hugging Face | 2368 ms | 4820 ms | 34 ms | 133 |
| 4 | ours | 94 ms | 165 ms | 47 ms | 256 |
| 4 | Hugging Face | 3745 ms | 6952 ms | 37 ms | 247 |
| 6 | ours | 104 ms | 212 ms | 54 ms | 372 |
| 6 | Hugging Face | 6047 ms | 15252 ms | 63 ms | 298 |
| 8 | ours | 146 ms | 301 ms | 86 ms | 450 |
| 8 | Hugging Face | 9860 ms | 21020 ms | 76 ms | 312 |

- **Where we win:** TTFT, by a lot. In static batching a new request waits for the whole current batch to finish.
- **Where Hugging Face wins:** time per token (TPOT) at 2, 4 and 8 per second. Nobody interrupts its batch once it has started. Ours pauses briefly to read new prompts.
- **At low load the tokens per second are about equal,** because both keep up. Throughput only separates systems once they are busy.
- The baseline has an advantage: it pays no network cost, while ours is timed from a separate client process.
- Each run is one random schedule. With 240 requests, p99 rests on the slowest two or three.

### Choices
| Choice | Why | Rejected |
|---|---|---|
| Only one thread touches the GPU | no locks around GPU state, so no races there | locks around the engine |
| Time measured in the client | includes everything a user would feel | the server's own timings, which leave out the network |
| Static batching takes whoever is waiting, up to 64 | a fair, simple baseline | waiting for a full batch, which would make it look worse |
| Greedy only; other temperatures are refused | an honest error beats silently ignoring a setting | accepting it and doing nothing |
| Listens on 127.0.0.1 only | there is no login, so it must not be reachable from the network | listening on every address |

### Read, in this order
1. `invariant/server.py`: `EngineThread._run()`, then `serve()`.
2. `invariant/model.py`: `build_batch()`, for the grouping.
3. `scripts/bench.py`: `http_run()` is our client, `HF.run()` is the baseline.

### Interview questions
1. **Why a separate engine thread?** A GPU step takes tens of milliseconds. On the network thread it would freeze every client's stream.
2. **Why SSE and not WebSockets?** Tokens go one way only. SSE is plain HTTP, and OpenAI clients already expect it.
3. **Why is static batching's TTFT so bad?** A new request waits for the longest answer in the current batch, then for its own turn.
4. **When would you choose static batching?** Offline jobs, where nobody is waiting for the first word.
5. **How did you find the p99 problem?** p50 looked fine and p99 didn't. I timed a decode step with and without a long prompt, and the gap grew with the number of running requests. That pointed to padding.

---

## Step 9: Many adapters in one batch

### What was done and why
A **LoRA adapter** is a small add-on that teaches the model one task. Until now the engine ran only the base model. Now each request in a batch can use a different adapter, or none.

### The core idea
Full fine-tuning would give every task its own copy of the big weight table `W`. LoRA keeps one shared `W` and adds a small detour:

```
             +--> W (big, shared) -------------------+
x (896) -----|                                       (+)--> y
             +--> A: 896 -> 16 --> B: 16 -> 896 --> x scale
                  "shrink"         "expand"
                  small, different for each request
```

16 is the **rank**. One adapter covers 7 weight tables in each of 24 layers: 8.8 million numbers, 17.6 MB. A full copy of the model is about 1 GB.

**Analogy:** one textbook for the whole class, and each student brings their own page of notes.

### Why this needs care in a batch
`W` is the same for everyone, so one large multiplication serves the whole batch. `A` and `B` differ per request. A simple loop over requests launches a crowd of tiny GPU jobs, and launching costs more than computing.

So decodes get **lanes**: one group of rows for each adapter in use, padded to the same height and multiplied in one call.

```
adapter 2: [row a] [row d]
adapter 0: [row b] [  .  ]      <- padding
adapter 1: [row e] [  .  ]
```

Prompts are different: all their tokens share one adapter, so each prompt gets its own pair of multiplications.

I timed three layouts with 64 requests and 28 adapters:

| Layout | Time per step |
|---|---|
| Lanes for the adapters in use | 117 ms |
| Copy A and B for every row | 176 ms |
| Lanes for all 28 slots, used or not | 177 ms |

**That was still too slow.** Without adapters the same step takes 49 ms, so adapters more than doubled it. Timing the parts showed why: the arithmetic is cheap, but there were hundreds of small GPU calls. Two changes fixed it:

1. **Join tables that read the same input.** Query, key and value all read the same `x`, so they became one table. So did the two halves of the MLP. 7 multiplications per layer became 4.
2. **Write our own GPU program (a Triton kernel).** Rows are sorted by adapter and cut into **tiles** of up to 16 rows that share one adapter. Every tile looks up its own adapter, so one GPU call serves them all. Prompts and decodes use the same code.

| 64 requests, 28 adapters | Time per step |
|---|---|
| Lanes, first version | 117 ms |
| Joined tables and one kernel | 66 ms |
| No adapters at all | 49 ms |

Why it mattered: we will report what invariance costs compared with the ordinary mode. If the ordinary mode is slow, invariant mode looks cheaper than it is. All timings in this part are quick profiles, not checked by `verify.py`.

### How do we know it's right?
There are two ways to compute the same thing:

```
ours:        W x  +  scale * B (A x)       adapter kept separate
answer key: (W + scale * B A) x            adapter merged into the weights
```

The answer key was made by PEFT, a well-known library, so none of our code is in it. The test: 36 requests, 8 adapters plus the base model, all in one batch.

| Run | Biggest logit difference | Limit | Same top token |
|---|---|---|---|
| fp32, one at a time | 0.00007 | 0.01 | 1152 of 1152 |
| fp32, all mixed together | 0.00016 | 0.01 | 1152 of 1152 |
| fp16, all mixed together | 0.17 | 0.5 | 1152 of 1152 |

The adapters changed 28 of 32 answers. That matters: if they changed nothing, this test would pass even with the adapters ignored.

**These 8 adapters are synthetic:** random numbers of the right size and shape. They prove the arithmetic, not that any task is done well. Trained ones come next.

### Choices
| Choice | Why | Rejected |
|---|---|---|
| One adapter = one flat row of GPU memory | loading it is a single copy, which matters when paging | 336 separate tensors |
| Every slot is the same size | any adapter fits any slot, no gaps | packing by size |
| Refuse files we don't fully support | a half-understood adapter gives wrong answers silently | load what we recognise and skip the rest |
| Slot number differs from adapter number in tests | mixing the two up would otherwise go unnoticed | adapter 3 in slot 3 |

### Read, in this order
1. `invariant/lora.py`: `LoraBatch.__init__()` builds the tiles. Then `read_adapter()`.
1. `invariant/kernels.py`: `_shrink` is A, `_expand` is B. Read the comment at the top first.
2. `scripts/check_adapters.py`: `reference()` and `compare()`.
3. `tests/test_lora_gpu.py`: `test_planted_bug_is_caught()` has five deliberate bugs.

### Interview questions
1. **What is LoRA?** A low-rank correction to a frozen weight table: `W x + scale * B(A x)`. You train and store only A and B.
2. **Why not merge the adapter into the weights?** For one adapter, do. For hundreds, each merged copy is about 1 GB, and requests with different weights can't share a batch.
3. **Why is multi-adapter batching hard?** The big multiplication is shared, but the small ones differ per request. Done simply, launching GPU calls dominates.
4. **How did you test it?** Against weights merged by PEFT in fp32, with all adapters mixed in one batch, plus planted bugs such as using a neighbour's adapter.
5. **Where does LoRA threaten invariance?** In the shrink. Fast versions add partial sums in whatever order they finish. Night 9 fixes the order.

---

## Step 10: Trained adapters, and 256 of them on a 4 GB GPU

### What was done and why
Two things. First, eight adapters that really learned something, so results aren't only about random numbers. Second, a pool that lets 256 adapters share 28 places on the GPU.

### Part 1: training eight small adapters
The Dolly dataset sorts its examples into 8 kinds of task: brainstorming, classification, summarization and so on. Each adapter trained on one kind, for 200 steps, about 2 to 3 minutes each.

Then every adapter was scored on 48 examples of every task, none of them seen in training. The score is **loss**: how surprised the model is by the right answer. Lower is better.

| Task | Base model | Its own adapter | Place among the 8 adapters |
|---|---|---|---|
| brainstorming | 2.535 | 2.419 | 1st |
| classification | 1.713 | 1.408 | 1st |
| closed QA | 1.557 | 1.224 | 1st |
| creative writing | 2.760 | 2.698 | 4th |
| general QA | 2.540 | 2.441 | 1st |
| information extraction | 1.307 | 1.016 | 1st |
| open QA | 2.584 | 2.399 | 3rd |
| summarization | 1.438 | 1.270 | 1st |

- All eight beat the base model on their own task. Six of the eight are the best there.
- The gaps between adapters are often small, and 48 examples is a small test. Much of the gain is shared: every adapter learned Dolly's answering style.
- They also match PEFT's merged weights in a mixed batch: within 0.0004 in fp32 (limit 0.01) and 0.22 in fp16 (limit 0.5).

The other 248 adapters are **synthetic**: random numbers of the right size. We say so wherever a number depends on them. Paging only cares about size.

### Part 2: the pool
256 adapters take 4.5 GB. The whole GPU has 4 GB. So all of them live in ordinary RAM, and 28 slots on the GPU hold the ones needed now.

```
Host RAM: 256 adapters           GPU: 28 slots
[a0][a1][a2] ... [a255]  --->    [a7 PINNED][a2 idle][a91 PINNED] ...
                        17.6 MB
                        about 3.5 ms
```

**Analogy:** a desk and a bookshelf. The desk holds 28 books. To open another, you put back the one you haven't touched for longest, but never one somebody is reading.

- **Pinned:** a running request uses it. Must not be evicted.
- **Idle:** still on the GPU, nobody is using it. The **least recently used (LRU)** goes first.
- **Prefetch:** look at the next few requests in the queue and start copying what they need while the GPU is busy with the current step.

(Careful with the word: "pinned" is also used for host RAM that the system may not move, which makes copies to the GPU fast. Different thing, same name.)

### Does each request really get its own adapter?
Every adapter was requested twice, in random order, so evicted ones had to come back.

| Check | Result |
|---|---|
| Bytes in the slot after each load, compared with the original | 510 of 510 identical |
| 30 requests run again, alone | 1 different, only at a near-tie |

### What went wrong
Reserving 4.5 GB of fast host memory in one piece failed, and so did pieces of 282 MB. PyTorch rounds each such piece up to a **power of two**: 4.5 GB asks for 8 GB, and 282 MB takes 512 MB. The fix was groups of 61 adapters, which come to 1023.7 MB: just under 1024, so almost nothing is wasted.

### Choices
| Choice | Why | Rejected |
|---|---|---|
| Evict the least recently used | popular adapters stay without any tuning | random, or first in first out |
| A pin lasts as long as the request is running | an adapter can't vanish in the middle of an answer | pinning for one step at a time |
| Copies use their own GPU queue ("stream") | a copy can overlap with computing. The GPU waits only for slots the step uses | copying in the main queue, which stalls everyone |
| Strict arrival order, even when all slots are taken | nobody starves | letting later requests overtake. Faster perhaps, and night 7 shows what we pay |

### Read, in this order
1. `invariant/pool.py`: all of it. It's short, and has no GPU code.
2. `invariant/lora.py`: `Slots.load()`, `Slots.wait()`, `HostStore`.
3. `invariant/scheduler.py`: `_leave()`, and the two places `plan()` uses the pool.
4. `tests/test_pool.py`: `LoraModel` and three planted bugs.

### Interview questions
1. **How do you serve 256 adapters on 4 GB?** Keep them in host RAM, page them into 28 fixed slots, evict the least recently used, and never evict one in use.
2. **Why fixed-size slots?** Every adapter has the same size, so any slot fits any adapter and there are no gaps.
3. **How can you copy into GPU memory while the GPU is computing?** Only into a slot no running request uses, on a separate stream. The next step waits for an event before reading it.
4. **Can one batch use 64 different adapters?** No, at most 28. A step can't use an adapter that isn't loaded.
5. **Are your 256 adapters real?** 8 are trained, 248 are synthetic. The trained ones show correctness, the synthetic ones create paging load.

---

## Step 11: When does paging adapters hurt?

### What was done and why
Keeping 256 adapters in RAM sounds risky: what if the GPU spends its time waiting for copies? I wrote down a prediction first, committed it, and only then measured. A prediction made afterwards proves nothing.

### The core idea: two different costs
- **Copying.** One adapter takes 3.3 ms to copy. At 6 new requests per second that is at most 20 ms of copying per second: the link is busy 2% of the time. Nobody should notice.
- **Waiting for a slot.** Running requests pin their adapters. If the requests running now need more different adapters than there are slots, a new request must wait for one of them to **finish**. That takes seconds, not milliseconds.

**Analogy:** a small library with 28 desks. Fetching a book takes a moment. Waiting for a reader to leave takes an hour.

### The prediction
**Little's law:** `requests running = arrivals per second x seconds each one stays`.

```
6 per second x about 4.6 s each   = about 28 requests running
28 requests, skewed popularity    = about 20 different adapters
so 20 slots just suffice, and 16 do not
```

Popularity follows a **Zipf** curve: a few adapters are very popular and most are rare. The skew number says how strongly. 0 means all are equal.

### The result
6 requests per second, 180 requests per run, skew 1.0:

| Slots | Capacity predicted | Capacity measured | TTFT p50 | TTFT p99 |
|---|---|---|---|---|
| 28 | 8.9 per s | enough | 105 ms | 0.33 s |
| 24 | 7.5 per s | enough | 106 ms | 1.0 s |
| 20 | 6.1 per s | enough | 143 ms | 1.5 s |
| **16** | **4.7 per s** | **4.5 per s** | **3150 ms** | **6.8 s** |
| 12 | 3.4 per s | 3.4 per s | 9117 ms | 20 s |
| 8 | 2.1 per s | 2.3 per s | 23429 ms | 47 s |

("Measured" is tokens per second divided by 72, the average answer length. It only shows the capacity when the system is overloaded.)

- **The knee is where the model said:** between 20 and 16 slots.
- **It is about slots, not the PCIe link.** A faster link would hardly help. More slots, or letting requests overtake, would.
- **Popularity matters.** With 28 slots and skew 1.5, p99 is 0.25 s. With all adapters equally popular it is 3.0 s.

**Where the model falls short:** it uses averages, so it can't see bad luck. With 20 to 24 slots the average is fine, yet p99 is already 1 to 1.5 s, because now and then many rare adapters arrive together. A model of averages predicts the cliff, not the bumps before it.

### Compared with PEFT
PEFT is the usual library for LoRA. The simple way to serve many adapters with it: take a group of requests that share an adapter, run them, swap, repeat. I gave it a fair chance: adapters waited in fast RAM and were copied into a model already loaded.

Same 40 requests, 1 per second:

| | TTFT p50 | TTFT p99 | Tokens per second |
|---|---|---|---|
| ours | 107 ms | 346 ms | 69 |
| PEFT, swapping | 42 s | 98 s | 22 |

The swap itself takes only 6 ms. The problem is that requests with different adapters can't share a batch: the average batch had 1.33 requests. PEFT can't keep up even at 1 per second, so its waiting time keeps growing for as long as the test lasts. Read its TTFT as "overloaded", not as a fixed number. (PEFT can also mix adapters in one batch. I haven't measured that.)

### Choices
| Choice | Why | Rejected |
|---|---|---|
| Commit the prediction before measuring | otherwise it could be adjusted to fit, even without meaning to | explaining the curve afterwards |
| Change the number of slots, keep the traffic the same | only one thing changes between runs | changing the load, which also changes step time |
| A model small enough to explain | five measured constants and one law | a full simulation that nobody can check in their head |

### Read, in this order
1. `invariant/paging_model.py`: all of it, about 40 lines.
2. `scripts/paging_sweep.py`: `constants()`, `SETTINGS`, then the `PEFT` class.
3. `results/pcie/prediction.json`, and `git log` to see that it came first.

### Interview questions
1. **What limits a multi-adapter server here?** The number of adapter slots, not the PCIe link. The link was busy 2% of the time at most.
2. **How did you predict it?** Little's law gives the number of requests running. The popularity curve gives how many different adapters they need. Compare that with the slots.
3. **What is Little's law?** Items in a system = arrival rate x time each stays. It holds whatever the distribution.
4. **Where was the model wrong?** In the tail. It uses averages, so it misses the bursts that already hurt p99 at 20 to 24 slots.
5. **How would you raise the limit?** Smaller slots, or let requests whose adapter is already loaded overtake, with a limit so nobody starves.

---

## Step 12: How often does the batch change your answer?

### What was done and why
This is the problem the whole project is about, measured properly. The same 512 prompts were answered alone, and then in company. Every answer was compared token by token, and every logit vector bit by bit.

### The core idea
```
(a + b) + c   is not always   a + (b + c)       in floating point
```
The GPU library picks the fastest order of adding for each batch shape. Another batch, another order, another last bit. Usually nobody sees it. But when two next words are almost tied, the last bit decides, and from there the whole answer goes another way.

**Analogy:** a coin standing on its edge. A breath from the next table decides which side it lands on.

### The result (standard mode, up to 64 tokens per answer)

| Compared with running alone | Answers changed | 95% interval | Requests with any logit changed |
|---|---|---|---|
| Realistic traffic, 8 requests per second | 25 of 512 (4.9%) | 3.3 to 7.1% | 512 of 512 |
| Fixed batches of 64 | 22 of 512 (4.3%) | 2.9 to 6.4% | 512 of 512 |
| Fixed batches of 8 | 27 of 512 (5.3%) | 3.6 to 7.6% | 512 of 512 |
| Alone, a second time (64 prompts) | 0 of 64 | | 0 of 64 |

- **About 1 answer in 20 changes** because of who else is in the batch.
- **The last row is the control.** The machine agrees with itself when the batch is the same. So it isn't random: it's the batch.
- **All requests are touched, few answers change.** The bits differ everywhere, but only near-ties turn into different words.
- **Always say the length.** These are answers of at most 64 tokens. Longer answers have more chances to tip over.
- An answer counts as changed only up to its end marker, which is what a user would see.

### Does the cheap fix work?
People suggest: always fill the batch to 64 rows, so the shape never changes. I tested it fairly, and **in that test it worked**: 8192 of 8192 logit vectors had the same bits, alone with 63 dummies or among 63 real neighbours.

But look at what it needs:

| Condition | Why it's a problem |
|---|---|
| Every decode step has exactly 64 rows | one lonely user costs as much as 64 |
| Every prompt is read in a step of its own | prompts and answers can't share a step, so others wait |
| A prompt is never split, and nobody is preempted | recomputing after preemption uses another shape, so other bits |

So it's a real option for a server that is always full. It isn't one for a server that mixes prompts and answers, which is what makes continuous batching fast.

### Choices
| Choice | Why | Rejected |
|---|---|---|
| 512 prompts and a 95% interval | with 64 prompts the result could have been anything from about 1% to 13% | a single percentage without an interval |
| Compare bits as well as words | words can match by luck | comparing text only |
| Stop comparing bits once the words differ | after that the inputs differ, so of course the bits do | counting everything, which looks more dramatic |
| The 8 trained adapters and the base model | real use, not random weights | synthetic adapters |

### Read, in this order
1. `scripts/divergence.py`: the list of runs at the top, then `lockstep()` and `served()`.
2. `invariant/stats.py`: `divergence()` and `wilson()`.
3. `tests/test_stats.py`: a four-line example you can check by hand.

### Interview questions
1. **Why does batching change the output of the same model?** Floating-point addition isn't associative, and the library's order of adding depends on the batch shape.
2. **Isn't that just randomness?** No. The same batch twice gives the same bits. It depends on the company, not on chance.
3. **How big is the effect?** 4.9% of answers up to 64 tokens, 95% interval 3.3 to 7.1%, on this model, GPU and set of prompts. Not a universal number.
4. **Why does it matter if both answers are fine?** You can't reproduce a bug, an evaluation or an audit if the answer depends on strangers' traffic.
5. **Why not just pad to 64?** It worked in a controlled test. It wastes work at low load, and breaks once prompts are split, mixed with answers, or recomputed.

---

## Step 13: The invariant kernels

### What was done and why
Now the fix. Every operation that adds numbers was rewritten so that the order of adding is always the same, whatever the batch looks like. Four kernels, about 60 lines.

### The core idea
**Fix the size of the pieces, never their number.**

```
Good: pieces of 64, at fixed places        Bad: always 4 pieces
100 tokens: [0-63][64-99]                  100 tokens: [0-24][25-49][50-74][75-99]
130 tokens: [0-63][64-127][128-129]        130 tokens: [0-32][33-65][66-98][99-129]
             ^ same first piece                          ^ every edge has moved
```

| Operation | What it adds up | How the order is fixed |
|---|---|---|
| Normalisation (RMSNorm) | one row of 896 numbers | one GPU program per row |
| Matrix multiply | 896 or 4864 products | same tile size for every batch, always first to last |
| LoRA | the same, with A and B | rows in tiles of 16, one adapter each |
| Attention | one value per earlier token | pieces of 64 at absolute positions, first to last |

Everything else (adding two vectors, SiLU, rotary positions) works on one number at a time. There is no order to get wrong.

### Attention is the hard one
A token can be computed in two ways: together with the whole prompt, or alone with everything before it in the cache. Both must give the same bits.

Softmax normally needs the largest score first, which means seeing all pieces. The kernel does it in one pass instead:

```
for each piece of 64:
    scores  = q . k
    new_top = max(top, scores)
    shrink what we have so far by exp(top - new_top)
    add this piece
```

A query at position 70 sees pieces [0-63] and [64-70]. If its neighbour in the tile is at position 500, the loop runs on. But for our query the later pieces are fully masked: multiply by exp(0) = 1, add 0. Nothing changes, not even the last bit.

### How it was tested
Six requests with different adapters, fed in six different ways: all at once, in pieces of 7, 16 or 65, prompt first and then one by one, and each in its own rhythm. Every logit of every position must have the same bits as running alone. They all do.

Two more tests keep this honest:
- In fp32 the answers must be **right**, not only repeatable. A kernel that always returns 0 is perfectly invariant.
- **Standard mode must fail** the same test. If it passed, the test would prove nothing.

### Choices
| Choice | Why | Rejected |
|---|---|---|
| Rows in a tile may belong to different requests | each row's sums don't involve its neighbours | one request per tile, which wastes the GPU |
| Attention reads the KV blocks where they lie | no copying each step | first copying them into one tidy tensor |
| Base and LoRA are rounded separately, then added | adding two numbers has no order to vary, so it's invariant anyway, and both modes share the LoRA kernel | the PRD's first plan: add in fp32 and round once. More accurate, but not needed |
| Logits leave in fp32 | fewer exact ties for first place | rounding to fp16 first |

### Read, in this order
1. `invariant/exact.py`: the comment at the top, `_norm`, then `_gemm`.
2. `_attention` in the same file, with the loop above next to it.
3. `tests/test_exact_gpu.py`: `HISTORY` lists the six ways.

### Interview questions
1. **What makes a kernel batch-invariant?** The order in which one output is summed must not depend on the batch shape. Fix the piece size and go through the pieces in one order.
2. **Why fixed size and not a fixed number of pieces?** With a fixed number, the edges move as the text grows, so the order changes.
3. **What is split-K?** Cutting one long sum into parts that run in parallel, then adding the parts. If they are added in the order they finish, the result can change from run to run. We don't split.
4. **How does your softmax work in one pass?** It keeps a running maximum and rescales the partial result whenever a larger score appears.
5. **Which operations did you leave alone?** Those that work on each number separately. Without a sum there is no order.

---

## Step 14: Proving it, and what it costs

### What was done and why
Two questions were left. Does it hold in a real, messy server, not only in tidy tests? And what do you pay for it?

### Proof: the same 512 prompts, now in invariant mode

| Compared with running alone | Logit vectors compared | Different |
|---|---|---|
| Realistic traffic, 8 requests per second | 32,768 | **0** |
| Batches of 64 | 32,768 | **0** |
| Batches of 8 | 32,768 | **0** |
| Stress: a server far too small (256 prompts) | 16,384 | **0** |
| Alone, a second time (64 prompts) | 4,096 | **0** |

Standard mode changed about 5% of the answers in the first three rows.

**The stress run** is the nasty one. All 256 prompts arrive at once, with very little KV memory and only 3 adapter slots. 49 times a request was thrown out and recomputed. 27 adapters were loaded on demand, into whichever slot was free. Prompts were cut into pieces. Still the same bits.

**A lesson in testing:** my first stress run also showed 0 differences, but its counter said 0 preemptions. With 3 slots and nine kinds of request, only about 3 could run at once, so memory never ran out. The test passed without testing anything. Now `verify.py` fails if the stress run didn't preempt and evict.

### Cost: 7%, and why my first two numbers were wrong

| Compared with | Invariant mode's speed | Fair? |
|---|---|---|
| My standard mode | 197% | no: that mode's attention copies the KV cache every step |
| The same, with my attention kernel | 110% | no: its normalisation was many small GPU calls |
| The same, with my normalisation kernel too | **93%** | yes: only the matrix multiplies differ |

A slow opponent makes anything look good. "Invariance is free" would have been a lovely headline, and false. So the number is **93% of the speed of the fastest version I could build without the guarantee** (about 981 against 1055 tokens per second, GPU always busy, two runs each). The two runs of one mode differ by up to 7% themselves, so read it as "a few percent to about ten".

Where the cost sits:

| One step | Fastest without guarantee | Invariant |
|---|---|---|
| 64 answers, one token each | 37 ms | 38 ms |
| One prompt of 500 tokens | 57 ms | 82 ms |

Small steps cost nothing extra: most of that time is spent launching GPU work. Long prompts cost 43% more, because there PyTorch's matrix multiply (NVIDIA's cuBLAS library) really is better than my simple kernel. So **the more prompt text your traffic has, the higher the price**.

### Right, not only repeatable
Against Hugging Face in fp32: largest logit error 0.0006 in fp32 and 0.21 in fp16. That is as good as standard mode.

### Read, in this order
1. `scripts/divergence.py`: "stress" in the comment at the top, then the end of `main()`.
2. `scripts/cost.py`: why the order of the runs is there and back again.
3. `invariant/exact.py`: `PagedModel`, the fair opponent, at the bottom.
4. `verify.py`: `invariance()` and `cost_of_invariance()`.

### Interview questions
1. **What does invariance cost?** 7% throughput against the fastest non-invariant version of the same engine, on this traffic. Up to 43% on a step that is one long prompt.
2. **"Same Command, Different Answer" reports about 3x for vLLM's kernels. Why is yours cheaper?** Not comparable. My baseline is my own engine, not vLLM's tuned one, and on a small model much of each step is launch time, which both modes pay.
3. **Why is preemption the hardest case?** A preempted request re-reads in one go what it first produced token by token. Different shape, same bits needed.
4. **How do you know your test tests something?** Standard mode must fail it, and the counters must show that preemption and eviction really happened.
5. **What does the guarantee not cover?** Another GPU, driver, library version or mode. Only greedy decoding so far.

---

## Step 15: Breaking the engine on purpose

### What was done and why
"0 differences" is only worth something if the check would have noticed a real mistake. So I made 11 broken copies of the engine, each with one realistic bug, and ran the checks on them.

### The two checks

| Check | Question |
|---|---|
| **bits** | Same request alone, and in a crowd with preemption and eviction: same bits? |
| **right** | Are the logits close to a clean engine running in fp32? |

### The result: 11 of 11 caught

| Bug | bits | right |
|---|---|---|
| Attention reads the next block-table entry | caught | caught |
| KV stored one place off | caught | caught |
| LoRA uses the neighbour's adapter | caught | caught |
| Each word also sees one later word | caught | caught |
| Split-K for small batches | **caught** | missed |
| Attention pieces counted from the newest token | **caught** | missed |
| Attention pieces added last to first in big batches | **caught** | missed |
| Evicted adapter still listed as present | **caught** | missed |
| Wrong position after preemption | **caught** | missed |
| LoRA scale forgotten | missed | **caught** |
| Adapter evicted while in use | the engine crashes | |

**You need both checks.** The three "order of adding" bugs give perfectly good answers, just not always the same ones. The forgotten scale gives the same wrong answer every time.

### The bug that got away
In my first version, "wrong position after preemption" passed both checks. The reason: in that small test nothing was ever preempted, so the broken line never ran. I simulated the scheduler to find a memory size that does preempt, and now the script refuses to count anything unless the clean engine preempts and evicts too.

This is the same mistake as the stress test in step 14. **A test that never reaches the code says nothing about it.**

### Choices
| Choice | Why | Rejected |
|---|---|---|
| Change the source text of a copy | tests the real kernels, compiled as usual | switches in the real code, which could be left on |
| The clean copy goes through the same run | otherwise the checks might "catch" everything, always | only running broken ones |
| Real adapters and real preemption | that is where the bugs live | toy inputs |

### Read, in this order
1. `scripts/break_engine.py`: the `BUGS` table is the whole idea.
2. `worker()` in the same file: the two checks.
3. `verify.py`: `injected_bugs()`.

### Interview questions
1. **How do you know your tests work?** I broke the engine in 11 ways and every one was caught. One slipped through at first, and that showed me a hole in the test.
2. **Which bug can't an accuracy test find?** One that only changes the order of adding. The answer is equally good, but not repeatable.
3. **Which bug can't a repeatability test find?** One that is always equally wrong, like a forgotten LoRA scale.
4. **What is this method called?** Mutation testing.

---

## Step 16: The same questions for vLLM

### What was done and why
vLLM is the engine people really use. It has its own batch-invariant mode, so an honest project must measure it, not talk around it. Version 0.36.0 runs on this 4 GB card.

### Finding 1: the paper's effect, on this laptop
One request, sent 24 times, alone each time. Nothing changes between the tries.

| vLLM | Base model | With a LoRA adapter |
|---|---|---|
| Normal mode, different results in 24 tries (3 prompts) | 1, 1, 1 | **21, 22, 24** |
| Its batch-invariant mode | 1, 1, 1 | 1, 1, 1 |

A "result" is the words plus the log-probability of each word. The words were usually the same: for one of the three prompts there were two different texts.

**Why?** vLLM's LoRA kernel cuts one long sum into parts that run at the same time (split-K). Each part adds itself to the total when it is done. Whoever finishes first goes first, and that changes from run to run. This is worse than batching: here **even the same batch twice** gives other bits. My own standard mode doesn't have this fault, because it has no split-K.

### Finding 2: vLLM's fix works too
128 prompts, alone against all together: normal mode changed 6 answers (4.7%, 95% interval 2.2 to 9.8%). Its invariant mode changed 0, and 8,192 of 8,192 steps gave the same log-probabilities.

So **my engine isn't the only one that can do this**. Say so before anyone asks.

### Finding 3: speed on the same 384 requests

| Tokens per second (3 runs) | Without guarantee | With guarantee | Price |
|---|---|---|---|
| My engine | 1356 to 1437 | 1251 to 1270 | about 8% |
| vLLM | 715 to 738 | 657 to 669 | about 10% |

**Don't say "I beat vLLM".** This is its worst case: a very small model, a small card, and CUDA graphs switched off to save memory. vLLM does far more around each step, and on a model this small that work counts heavily. On a data-centre card with a big model I'd expect it to win easily. Its invariant mode also had room for only 12,288 tokens of KV here.

### Choices
| Choice | Why | Rejected |
|---|---|---|
| Laptop instead of Kaggle | the effect shows here; and Kaggle's T4 is too old for vLLM's fix (it needs compute capability 8.0, the T4 has 7.5) | asking for an account for a weaker test |
| Bits and speed in separate runs | the long run touched swap memory: harmless for bits, but it voids timing | keeping a doubtful speed number |
| Prefix caching off | otherwise a repeated prompt skips most of the work | vLLM's default, which would test something else |

### Read, in this order
1. `scripts/vllm_check.py`: the comment at the top.
2. `scripts/vllm_speed.py`: both engines get the same list of requests.

### Interview questions
1. **vLLM already has this. Why build it?** To understand it down to the kernels, and to prove it through preemption and adapter paging on a 4 GB card. Not because it's new.
2. **Where does vLLM still win?** Nearly everything else: big models, many GPUs, sampling, hundreds of models, prefix caching, years of tuning.
3. **What is the difference between run-to-run and batch-to-batch changes?** Run to run: parts finish in random order. Batch to batch: the shape changes the order. Fixing the first doesn't fix the second.
4. **Why are your numbers higher than vLLM's?** Tiny model, small card, no CUDA graphs. That comparison says little about real servers.

---

## Step 17: One page that can't lie

### What was done and why
Most people will only read the README. So it has four plots, the main numbers, and the limits, and `verify.py` checks that the numbers in the text are the measured ones.

### The core idea
```
raw traces --> claims.json --> README text and plots
     ^______________|_______________|
          verify.py recomputes and compares
```
If someone (me included) edits "93.0%" to "99.0%" in the README, the check fails. One of the tampering tests does exactly that.

### Choices
| Choice | Why | Rejected |
|---|---|---|
| Say on the first screen that vLLM has this too | an interviewer will know, and hiding it costs all trust | mentioning it at the bottom |
| Cost against the fastest opponent | 93% is honest; "twice as fast" compares with my own slow attention | the prettier number |
| Show where Hugging Face and vLLM win | results without a loser look tuned | leaving those rows out |
| A log scale for waiting times | 0.1 s and 47 s must fit in one picture | a linear scale, where every small value looks like zero |

### The project in 30 seconds
Practise saying this:

> "Language model servers put many users in one batch, and that changes the last bits of the maths. I measured it: about 5% of answers changed. I built an engine for a 4 GB laptop GPU where that can't happen, because every sum is done in a fixed order. I checked 118,784 logit vectors, also with interrupted requests and swapped adapters, and none differed. It costs about 7% of the speed. vLLM can do this too; I built mine to understand it down to the kernels, and to prove it."

### Interview questions
1. **What was the hardest part?** Attention. A token must get the same bits whether it came with the prompt or was generated later, so the pieces sit at absolute positions.
2. **What did you get wrong?** Three things. A stress test that never stressed anything. A cost comparison against an opponent that was slow for other reasons. A planted bug my test missed. All three are written up in steps 14 and 15.
3. **What would you do next?** A faster matrix multiply for long prompts, since that is where the cost is. Then sampling with a seed per request.

---

## Can you explain it?
Close the file and try these aloud:
1. Why (2048 + 1) + 1 gives 2048 in fp16.
2. The difference between deterministic and batch-invariant.
3. The one loop that makes our kernel safe.
4. Why we need an answer key as well as the bit-for-bit test.
5. Where position 20 lives if the block table is [7, 2, 9] and blocks hold 16 tokens.

**That was the last step.** Now cover the answers and try the questions.
