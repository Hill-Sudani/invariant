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
from invariant.lora import LoraBatch, Slots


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
        self.mgr = BlockManager(num_blocks, block_size)
        shape = (c.layers, num_blocks * block_size, c.kv_heads, c.head_dim)
        self.K, self.V = (torch.zeros(shape, dtype=dtype, device=device) for _ in range(2))
        self.slots = Slots(c, adapter_slots, rank, dtype, device) if adapter_slots else None
        inv = 1.0 / c.theta ** (torch.arange(0, c.head_dim, 2, dtype=torch.float32) / c.head_dim)
        ang = torch.outer(torch.arange(c.max_len, dtype=torch.float32), inv).repeat(1, 2)
        self.cos, self.sin = ang.cos().to(device), ang.sin().to(device)

    def norm(self, x, w):
        x = x.float()       # squares overflow fp16 above 255, so normalise in fp32
        return (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.cfg.eps) * w.float()).to(self.dtype)

    def linear(self, x, name, lora=None):
        y = F.linear(x, self.w[name + ".weight"], self.w.get(name + ".bias"))
        return lora.add(y, x, name) if lora else y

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
        c, bt = self.cfg, build_batch(self.mgr, work, self.device)
        lora = LoraBatch(self.slots, [len(n) for _, n in work], slots, self.device) if slots and any(s is not None for s in slots) else None
        T = len(bt.tokens); x = F.embedding(bt.tokens, self.w["embed_tokens.weight"])
        for l in range(c.layers):
            p = f"layers.{l}."
            h = self.norm(x, self.w[p + "input_layernorm.weight"])
            q = self.linear(h, p + "self_attn.q_proj", lora).view(T, c.heads, c.head_dim)
            k = self.linear(h, p + "self_attn.k_proj", lora).view(T, c.kv_heads, c.head_dim)
            v = self.linear(h, p + "self_attn.v_proj", lora).view(T, c.kv_heads, c.head_dim)
            # store new K and V first, then attend over the cache only (PRD D10)
            self.K[l].index_copy_(0, bt.write, self.rope(k, bt.pos)); self.V[l].index_copy_(0, bt.write, v)
            x = x + self.linear(self.attention(self.rope(q, bt.pos), l, bt), p + "self_attn.o_proj", lora)
            h = self.norm(x, self.w[p + "post_attention_layernorm.weight"])
            up = F.silu(self.linear(h, p + "mlp.gate_proj", lora)) * self.linear(h, p + "mlp.up_proj", lora)
            x = x + self.linear(up, p + "mlp.down_proj", lora)
        x = self.norm(x if all_logits else x[bt.last], self.w["norm.weight"])
        return F.linear(x, self.w["embed_tokens.weight"]).float()
