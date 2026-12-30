"""LoRA adapters: y = W x + scale * B (A x), where each request in the batch may use a different A and B.

A slot is one flat row of GPU memory holding a whole adapter, so loading one is a single copy.
A[name] and B[name] are views into those rows, indexed by slot.
"""
import json
from concurrent.futures import ThreadPoolExecutor
import torch
from safetensors import safe_open
from invariant.pool import AdapterPool

MODULES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def module_dims(c) -> dict:
    """module -> (in_features K, out_features N)"""
    kv = c.kv_heads * c.head_dim
    return dict(zip(MODULES, [(c.hidden, c.hidden), (c.hidden, kv), (c.hidden, kv), (c.hidden, c.hidden),
                              (c.hidden, c.ffn), (c.hidden, c.ffn), (c.ffn, c.hidden)]))


def layout(c, rank) -> tuple:
    """-> ({(name, "A" | "B"): (offset, shape)}, total parameters)"""
    at, out = 0, {}
    for l in range(c.layers):
        for m, (K, N) in module_dims(c).items():
            for which, shape in (("A", (rank, K)), ("B", (N, rank))):
                out[f"layers.{l}.{m}", which] = (at, shape); at += shape[0] * shape[1]
    return out, at


def read_adapter(path, c, rank, dtype=torch.float16) -> tuple:
    """Read a PEFT adapter folder -> (flat CPU tensor, scale). Refuses anything this engine would get silently wrong."""
    cfg = json.load(open(f"{path}/adapter_config.json"))
    if cfg["r"] != rank: raise ValueError(f"{path}: rank {cfg['r']}, this pool holds rank {rank}")
    for k in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern", "modules_to_save", "fan_in_fan_out"):
        if cfg.get(k): raise ValueError(f"{path}: {k} is not supported")
    if cfg.get("bias", "none") != "none": raise ValueError(f"{path}: trained biases are not supported")
    lay, n = layout(c, rank); flat = torch.zeros(n, dtype=dtype); left = dict(lay)
    with safe_open(f"{path}/adapter_model.safetensors", "pt") as f:
        for k in f.keys():
            name, kind = k.removeprefix("base_model.model.model.").removesuffix(".weight").rsplit(".lora_", 1)
            if (name, kind) not in left: raise ValueError(f"{path}: unexpected tensor {k}")
            at, shape = left.pop((name, kind)); t = f.get_tensor(k)
            if tuple(t.shape) != shape: raise ValueError(f"{path}: {k} has shape {tuple(t.shape)}, expected {shape}")
            flat[at:at + t.numel()] = t.flatten()
    if any((name, "A" if w == "B" else "B") not in left for name, w in left): raise ValueError(f"{path}: an A without its B")
    return flat, cfg["lora_alpha"] / rank           # modules the adapter does not have stay zero: no effect


class Slots:
    def __init__(self, c, num, rank=16, dtype=torch.float16, device="cuda"):
        lay, n = layout(c, rank); self.num, self.rank = num, rank
        self.flat = torch.zeros(num, n, dtype=dtype, device=device); self.scale = torch.zeros(num, dtype=dtype, device=device)
        self.A, self.B = {}, {}
        for (name, w), (at, (r, k)) in lay.items(): getattr(self, w)[name] = self.flat[:, at:at + r * k].view(num, r, k)

        self.stream = torch.cuda.Stream(); self.ready = {}

    def load(self, slot, flat, scale):
        """Start the copy on a separate stream, so it can overlap with a step that does not use this slot.
        Safe because a slot is only refilled between steps and only when no running request uses it."""
        with torch.cuda.stream(self.stream): self.flat[slot].copy_(flat, non_blocking=True); self.ready[slot] = self.stream.record_event()
        self.scale[slot] = scale

    def wait(self, slots):
        """Make the GPU (not the CPU) wait until these slots have arrived."""
        for s in slots:
            if s in self.ready: torch.cuda.current_stream().wait_event(self.ready.pop(s))


class HostStore:
    """Every adapter in pinned host RAM, in the layout of a GPU slot, so loading one is a single DMA copy.
    PyTorch rounds each pinned allocation up to a power of two, so one 4.5 GB piece would really take 8 GB.
    61 rank-16 adapters are 1023.7 MiB: just under 1 GiB, almost nothing wasted."""
    GROUP = 61

    def __init__(self, folders, c, rank=16, dtype=torch.float16):
        self.index = {f.rstrip("/").rsplit("/", 1)[-1]: i for i, f in enumerate(folders)}; n = layout(c, rank)[1]
        if len(self.index) != len(folders): raise ValueError("two adapters have the same name")
        self.parts = [torch.empty(min(self.GROUP, len(folders) - i), n, dtype=dtype, pin_memory=True) for i in range(0, len(folders), self.GROUP)]
        def read(i): flat, s = read_adapter(folders[i], c, rank, dtype); self.parts[i // self.GROUP][i % self.GROUP] = flat; return s
        with ThreadPoolExecutor(4) as ex: self.scale = list(ex.map(read, range(len(folders))))      # 4 readers: twice as fast as 1 or 8 here

    def get(self, name): i = self.index[name]; return self.parts[i // self.GROUP][i % self.GROUP], self.scale[i]
    def pool(self, slots): return AdapterPool(slots.num, self.index, lambda name, s: slots.load(s, *self.get(name)))


class LoraBatch:
    """Which tokens use which slot in this step. sizes: tokens per request; slots: slot per request, None = base model.

    Prompts:  one pair of matmuls per request (many tokens share one adapter).
    Decodes:  one lane per adapter, [adapters, most rows of any adapter, features], then two batched matmuls.
    """
    def __init__(self, pool, sizes, slots, device):
        self.pool, self.prompts, off, by = pool, [], 0, {}
        for n, s in zip(sizes, slots, strict=True):
            if s is not None and not 0 <= s < pool.num: raise ValueError(f"slot {s} does not exist")
            if s is not None and n > 1: self.prompts.append((slice(off, off + n), s))
            elif s is not None: by.setdefault(s, []).append(off)
            off += n
        pool.wait({s for s in slots if s is not None})
        t = lambda x: torch.tensor(x, device=device)
        self.used = sorted(by); self.lanes = max(map(len, by.values()), default=0)
        if by:
            self.sel = t(self.used)
            self.rows = t([r for s in self.used for r in by[s]])
            self.at = t([i * self.lanes + j for i, s in enumerate(self.used) for j in range(len(by[s]))])

    def add(self, y, x, name):
        """y += scale * B (A x), in place"""
        p = self.pool; A, B = p.A[name], p.B[name]
        for rows, s in self.prompts: y[rows] += (x[rows] @ A[s].T * p.scale[s]) @ B[s].T
        if self.used:
            U = len(self.used); X = x.new_zeros(U * self.lanes, x.shape[1]); X[self.at] = x[self.rows]
            h = torch.bmm(X.view(U, self.lanes, -1), A[self.sel].mT) * p.scale[self.sel, None, None]
            y[self.rows] += torch.bmm(h, B[self.sel].mT).view(U * self.lanes, -1)[self.at]
        return y
