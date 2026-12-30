# Invariant

A multi-adapter LoRA serving engine for one 4 GB laptop GPU, with a mode where a request's logits are bit-for-bit identical no matter what else is in the batch.

**Status: night 2 of 12 in progress. There is no serving engine yet.** The model code and paged KV cache exist and pass their tests; the full comparison with Hugging Face has not completed yet. Also in place: pinned environment, fp32 references, hashed trace format, `verify.py`, and a kernel test showing the approach works on this GPU.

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

Prompts in `data/prompts.jsonl` are from Databricks Dolly-15k (CC BY-SA 3.0).
