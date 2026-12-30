"""Qwen2.5 forward pass over a paged KV cache. Standard mode: ordinary PyTorch kernels.

Tokens of all requests are packed into one flat list, so prefill (many tokens of a request) and
decode (one token) can share a step. Only attention needs to know which request a token belongs to.
"""
import json
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from safetensors import safe_open
from invariant.kv import BlockManager
from invariant.lora import GROUPS, LoraBatch, Slots


@dataclass
class Config:
    hidden: int; layers: int; heads: int; kv_heads: int; ffn: int; vocab: int; theta: float; eps: float; max_len: int = 4096

    @property
    def head_dim(self): return self.hidden // self.heads

    @staticmethod
    def load(path):
        c = json.load(open(f"{path}/config.json"))
        assert c["tie_word_embeddings"] and not c.get("use_sliding_window"), "unsupported variant"
        theta = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]
        return Config(c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"],
                      c["intermediate_size"], c["vocab_size"], theta, c["rms_norm_eps"])


@dataclass
class Group:
    """Requests whose attention runs together, padded to a common size."""
    read: torch.Tensor        # [B, L]        physical slots holding each request's K and V, padded
    qmap: torch.Tensor        # [B, Q]        flat index of each request's query tokens, padded
    mask: torch.Tensor        # [B, 1, Q, L]  True = may attend
    src: torch.Tensor         # [t]           real (not padding) positions in the [B * Q] output
    dst: torch.Tensor         # [t]           the flat token each of them belongs to


@dataclass
class Batch:
    """Index tensors for one step, built once on the CPU and shared by all layers."""
    tokens: torch.Tensor      # [T]  token ids, requests back to back
    pos: torch.Tensor         # [T]  position of each token inside its own request
    write: torch.Tensor       # [T]  physical slot where this token's K and V go
    last: torch.Tensor        # [B]  flat index of each request's last token
    groups: list


def build_batch(mgr: BlockManager, work: list, device, prefill_group=4) -> Batch:
    """work: [(sid, new_tokens)]. Reserves KV slots, then describes the step."""
    t = lambda x: torch.tensor(x, device=device)
    toks, pos, write, last, rows = [], [], [], [], []
    for sid, new in work:
        start = mgr.seqs[sid].length if sid in mgr.seqs else 0
        rows.append((sid, start, len(new), len(toks)))
        write += mgr.extend(sid, len(new)); toks += new; pos += range(start, start + len(new)); last.append(len(toks) - 1)
    # Decodes (one query) go together. Prompts are grouped by length: padding 60 decodes to a
    # 600-token prompt would make attention do hundreds of times the useful work.
    decode = [r for r in rows if r[2] == 1]; prefill = sorted((r for r in rows if r[2] > 1), key=lambda r: r[2])
    groups = []
    for g in ([decode] if decode else []) + [prefill[i:i + prefill_group] for i in range(0, len(prefill), prefill_group)]:
        Q, L = max(n for _, _, n, _ in g), max(s + n for _, s, n, _ in g)
        read, qmap, qpos, src, dst = [], [], [], [], []
        for b, (sid, s, n, off) in enumerate(g):
            read.append(mgr.slots(sid, 0, s + n) + [0] * (L - s - n))
            qmap.append(list(range(off, off + n)) + [off] * (Q - n))
            qpos.append(list(range(s, s + n)) + [s] * (Q - n))              # padding queries: valid row, discarded
            src += range(b * Q, b * Q + n); dst += range(off, off + n)
        # causal, and key position <= query position < length also hides the padding keys
        mask = (torch.arange(L, device=device)[None, None, :] <= t(qpos)[:, :, None])[:, None]
        groups.append(Group(t(read), t(qmap), mask, t(src), t(dst)))
    return Batch(t(toks), t(pos), t(write), t(last), groups)


class Model:
    def __init__(self, path, num_blocks, block_size=16, dtype=torch.float16, device="cuda", adapter_slots=0, rank=16):
        self.cfg = c = Config.load(path); self.dtype, self.device = dtype, device
        self.w = {}
        with safe_open(f"{path}/model.safetensors", "pt") as f:
            for k in f.keys(): self.w[k.removeprefix("model.")] = f.get_tensor(k).to(device, dtype)
        self.fused = {}                         # (layer, group) -> weight, bias, sizes. self.w keeps views of the parts
        for l in range(c.layers):
            for g, mods in GROUPS.items():
                names = [f"layers.{l}.{m}" for m in mods]; both = []
                for kind in (".weight", ".bias"):
                    parts = [self.w.pop(n + kind) for n in names if n + kind in self.w]; both.append(torch.cat(parts) if parts else None)
                    if parts: self.w |= {n + kind: v for n, v in zip(names, both[-1].split([len(p) for p in parts]))}
                self.fused[l, g] = (*both, [len(self.w[n + ".weight"]) for n in names])
        self.mgr = BlockManager(num_blocks, block_size)
        shape = (c.layers, num_blocks * block_size, c.kv_heads, c.head_dim)
        self.K, self.V = (torch.zeros(shape, dtype=dtype, device=device) for _ in range(2))
        self.slots = Slots(c, adapter_slots, rank, dtype, device) if adapter_slots else None
        inv = 1.0 / c.theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float32) / c.head_dim)
        ang = torch.outer(torch.arange(c.max_len, dtype=torch.float32), inv).repeat(1, 2)
        self.cos, self.sin = ang.cos().to(device), ang.sin().to(device)

    # The operations that add numbers up. exact.py replaces them for invariant mode.
    def batch(self, work): return build_batch(self.mgr, work, self.device)
    def matmul(self, x, W, b): return F.linear(x, W, b)
    def head(self, x): return F.linear(x, self.w["embed_tokens.weight"]).float()

    def norm(self, x, w):
        x = x.float()       # squares overflow fp16 above 255, so normalise in fp32
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.cfg.eps) * w.float()).to(self.dtype)

    def linear(self, x, layer, group, lora):
        """One matmul for all weight tables that read x -> one output per table"""
        W, b, sizes = self.fused[layer, group]; y = self.matmul(x, W, b)
        return (lora.add(y, x, layer, group) if lora else y).split(sizes, -1)

    def rope(self, x, pos):                       # x: [T, heads, head_dim]
        a, b = x.chunk(2, -1); cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]
        return (x.float() * cos + torch.cat((-b, a), -1).float() * sin).to(self.dtype)

    def attention(self, q, l, bt):
        c, res = self.cfg, torch.empty(len(q), self.cfg.hidden, dtype=self.dtype, device=self.device)
        for g in bt.groups:
            k, v = (kv[l][g.read].transpose(1, 2).repeat_interleave(c.heads // c.kv_heads, 1) for kv in (self.K, self.V))
            out = F.scaled_dot_product_attention(q[g.qmap].transpose(1, 2), k, v, attn_mask=g.mask)
            res[g.dst] = out.transpose(1, 2).reshape(-1, c.hidden)[g.src]
        return res

    @torch.inference_mode()
    def step(self, work: list, all_logits=False, slots=None):
        """Run one step. slots: the adapter slot of each request, None = base model. Returns fp32 logits: one row per request, or per token with all_logits."""
        c, bt = self.cfg, self.batch(work)
        lora = LoraBatch(self.slots, [len(n) for _, n in work], slots, self.device) if slots and any(s is not None for s in slots) else None
        T = len(bt.tokens); x = F.embedding(bt.tokens, self.w["embed_tokens.weight"])
        for l in range(c.layers):
            p = f"layers.{l}."
            h = self.norm(x, self.w[p + "input_layernorm.weight"])
            q, k, v = (t.reshape(T, -1, c.head_dim) for t in self.linear(h, l, "qkv", lora))
            # store new K and V first, then attend over the cache only (PRD D10)
            self.K[l].index_copy_(0, bt.write, self.rope(k, bt.pos)); self.V[l].index_copy_(0, bt.write, v)
            x = x + self.linear(self.attention(self.rope(q, bt.pos), l, bt), l, "o", lora)[0]
            h = self.norm(x, self.w[p + "post_attention_layernorm.weight"])
            gate, up = self.linear(h, l, "gate_up", lora)
            x = x + self.linear(F.silu(gate) * up, l, "down", lora)[0]
        return self.head(self.norm(x if all_logits else x[bt.last], self.w["norm.weight"]))
