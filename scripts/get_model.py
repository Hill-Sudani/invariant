"""Download the pinned model revision into models/ (kept on D:, never in the C: cache)."""
import sys
from huggingface_hub import HfApi, snapshot_download
REPO = "Qwen/Qwen2.5-0.5B-Instruct"
rev = HfApi().model_info(REPO).sha
p = snapshot_download(REPO, revision=rev, local_dir="models/qwen2.5-0.5b-instruct")
open("models/REVISION", "w").write(f"{REPO}@{rev}\n"); print(p, rev)
