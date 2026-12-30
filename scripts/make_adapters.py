"""Synthetic adapters in PEFT's file format: random weights, NOT trained. Usage: make_adapters.py COUNT

They have the size and shape of real ones, which is all that paging and speed depend on. B is scaled so the change to
each weight matrix is 5% of that matrix (Frobenius norm): big enough to change answers, so a mix-up cannot go unnoticed.
"""
import json, math, sys, torch
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file
from invariant.lora import MODULES, layout
from invariant.model import Config
M, RANK, ALPHA, SIZE = "models/qwen2.5-0.5b-instruct", 16, 32, 0.05


def make(i, c, norms):
    g = torch.Generator("cuda").manual_seed(1000 + i); lay, _ = layout(c, RANK); out = {}
    for name in dict.fromkeys(n for n, _ in lay):
        (_, (r, K)), (_, (N, _)) = lay[name, "A"], lay[name, "B"]
        A = (torch.rand(r, K, generator=g, device="cuda") * 2 - 1) / math.sqrt(K); B = torch.randn(N, r, generator=g, device="cuda")
        B *= SIZE * norms[name] / ((B @ A).norm() * ALPHA / RANK)
        for w, t in (("A", A), ("B", B)): out[f"base_model.model.model.{name}.lora_{w}.weight"] = t.half().cpu().contiguous()
    d = Path(f"adapters/syn{i:03d}"); d.mkdir(parents=True, exist_ok=True); save_file(out, d / "adapter_model.safetensors", {"format": "pt"})
    cfg = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": M, "r": RANK, "lora_alpha": ALPHA, "lora_dropout": 0.0,
           "bias": "none", "target_modules": [m.split(".")[1] for m in MODULES], "inference_mode": True}
    (d / "adapter_config.json").write_text(json.dumps(cfg, indent=1) + "\n", newline="\n")


def main():
    c = Config.load(M)
    with safe_open(f"{M}/model.safetensors", "pt") as f:
        norms = {k[6:-7]: f.get_tensor(k).cuda().float().norm() for k in f.keys() if k.endswith("proj.weight")}
    for i in range(int(sys.argv[1])): make(i, c, norms)


if __name__ == "__main__": main()
