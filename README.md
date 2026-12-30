# Invariant

A multi-adapter LoRA serving engine for one 4 GB laptop GPU, with a mode where a request's logits are bit-for-bit identical no matter what else is in the batch.

**Status: night 6 of 12.** Working: our own Qwen2.5 forward pass over a paged KV cache, checked against Hugging Face; continuous batching with recompute preemption; an OpenAI-style streaming API, benchmarked against Hugging Face static batching. 256 LoRA adapters (8 trained, 248 synthetic) paged through 28 GPU slots, checked against PEFT-merged weights. Not built yet: invariant mode.

Read [docs/PRD.md](docs/PRD.md) for the design, the reasons behind it, prior work, and what is and isn't new.

New to the ideas? Start with [docs/LEARNING.md](docs/LEARNING.md), which explains each step in plain language.

## Run

From Windows, using WSL2 Ubuntu 24.04. Nothing is installed system-wide.

```bash
wsl -d Ubuntu -- bash scripts/bootstrap_wsl.sh
wsl -d Ubuntu -- bash scripts/get_headers.sh
wsl -d Ubuntu -- bash w.sh python scripts/get_model.py
wsl -d Ubuntu -- bash w.sh python verify.py --live
```

`python verify.py` without `--live` needs only the standard library.

Prompts in `data/prompts.jsonl` and the training data of the 8 adapters are from Databricks Dolly-15k (CC BY-SA 3.0).
