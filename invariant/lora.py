"""LoRA adapters: y = W x + scale * B (A x), where each request in the batch may use a different A and B.

A slot is one flat row of GPU memory holding a whole adapter, so loading one is a single copy.
A[name] and B[name] are views into those rows, indexed by slot.
"""
import json
from concurrent.futures import ThreadPoolExecutor
import torch
from safetensors import safe_open
from invariant.kernels import BM, lora_add
from invariant.pool import AdapterPool

# Weight tables that read the same input are stored and multiplied as one: 4 matmuls per layer instead of 7.
GROUPS = {"qkv": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "o": ["self_attn.o_proj"],
          "gate_up": ["mlp.gate_proj", "mlp.up_proj"], "down": ["mlp.down_proj"]}
MODULES = [m for g in GROUPS.values() for m in g]


def module_dims(c) -> dict:
    """module -> (in_features K, out_features N)"""
    kv = c.kv_heads * c.head_dim
    return dict(zip(MODULES, [(c.hidden, c.hidden), (c.hidden, kv), (c.hidden, kv), (c.hidden, c.hidden),
                              (c.hidden, c.ffn), (c.hidden, c.ffn), (c.ffn, c.hidden)]))


def layout(c, rank) -> tuple:
    """-> ({(name, "A" | "B"): (offset, shape)}, total parameters)"""
    at, out, dims = 0, {}, module_dims(c)
    for l in range(c.layers):
        for mods in GROUPS.values():            # the As of a group are neighbours, and so are its Bs
            for which in "AB":
                for m in mods:
                    shape = (rank, dims[m][0]) if which == "A" else (dims[m][1], rank)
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
        if rank != 16: raise ValueError("the kernels are written for rank 16")
        lay, n = layout(c, rank); self.num, self.rank = num, rank
        self.flat = torch.zeros(num, n, dtype=dtype, device=device); self.scale = torch.zeros(num, dtype=dtype, device=device)
        self.A, self.B = {}, {}
        for (name, w), (at, (r, k)) in lay.items(): getattr(self, w)[name] = self.flat[:, at:at + r * k].view(num, r, k)

        self.fused = {}                         # (layer, group) -> A [slots, modules * rank, K], B [slots, all N, rank], column where each later module starts
        for l in range(c.layers):
            for g, mods in GROUPS.items():
                names = [f"layers.{l}.{m}" for m in mods]; K = self.A[names[0]].shape[2]; Ns = [self.B[n].shape[1] for n in names]
                a, b = lay[names[0], "A"][0], lay[names[0], "B"][0]; R = rank * len(mods)
                self.fused[l, g] = (self.flat[:, a:a + R * K].view(num, R, K), self.flat[:, b:b + sum(Ns) * rank].view(num, sum(Ns), rank), [sum(Ns[:i]) for i in range(1, len(Ns))])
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
    Rows are sorted by adapter and cut into tiles of up to BM rows that share one. See kernels.py."""
    def __init__(self, pool, sizes, slots, device):
        self.pool, by, off = pool, {}, 0
        for n, s in zip(sizes, slots, strict=True):
            if s is not None and not 0 <= s < pool.num: raise ValueError(f"slot {s} does not exist")
            if s is not None: by.setdefault(s, []).extend(range(off, off + n))
            off += n
        pool.wait(by); perm, start, count, slot = [], [], [], []
        for s, rows in by.items():
            for i in range(0, len(rows), BM): start.append(len(perm) + i); count.append(min(BM, len(rows) - i)); slot.append(s)
            perm += rows
        self.tiles = [torch.tensor(v, dtype=torch.int32, device=device) for v in (perm, start, count, slot)]

    def add(self, y, x, layer, group):
        """y += scale * B (A x), in place"""
        A, B, edges = self.pool.fused[layer, group]; return lora_add(y, x, A, B, self.pool.scale, edges, self.tiles)
