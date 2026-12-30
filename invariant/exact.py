"""Invariant mode: a token's numbers depend only on its own request, never on what shares the batch.

Floating-point sums depend on the order of adding. PyTorch's kernels pick an order that suits the batch shape, so the bits change
with the batch. Here every sum has one fixed order, whatever the shape:

  norm        one program per row, over the whole row
  matmul      the same tile size always, K in ascending order, no split-K
  LoRA        kernels.py already works this way (tiles of rows, one adapter each)
  attention   keys and values in chunks of 64 at absolute positions 0-63, 64-127, ... in ascending order.
              A query at position p meets the same chunks whether the earlier tokens came in one step or one by one
"""
import torch, triton, triton.language as tl
from invariant.model import Model
CHUNK, BQ = 64, 16


@triton.jit
def _norm(x, w, y, H, eps, BH: tl.constexpr):
    r = tl.program_id(0); i = tl.arange(0, BH); on = i < H
    v = tl.load(x + r * H + i, mask=on, other=0.0).to(tl.float32)
    s = tl.rsqrt(tl.sum(v * v, axis=0) / H + eps)
    tl.store(y + r * H + i, (v * s * tl.load(w + i, mask=on, other=0.0).to(tl.float32)).to(y.dtype.element_ty), mask=on)


@triton.jit
def _gemm(x, w, b, y, M, N, K, sx, HAS_BIAS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0); nn = tl.cdiv(N, BN); m = (pid // nn) * BM + tl.arange(0, BM); n = (pid % nn) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        a = tl.load(x + m[:, None] * sx + k[None, :], mask=(m[:, None] < M) & (k[None, :] < K), other=0.0)
        c = tl.load(w + n[None, :].to(tl.int64) * K + k[:, None], mask=(k[:, None] < K) & (n[None, :] < N), other=0.0)
        acc = tl.dot(a, c, acc, allow_tf32=False)
    if HAS_BIAS: acc += tl.load(b + n, mask=n < N, other=0.0).to(tl.float32)[None, :]
    tl.store(y + m[:, None].to(tl.int64) * N + n[None, :], acc.to(y.dtype.element_ty), mask=(m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _attention(q, Kc, Vc, out, pos, table, start, count, req, tiles, width, heads, per_kv, kv_heads, scale,
               D: tl.constexpr, C: tl.constexpr, BS: tl.constexpr, BQ: tl.constexpr):
    """One program = up to BQ queries of one request, one head. Softmax is built up chunk by chunk."""
    pid = tl.program_id(0); t = pid % tiles; h = pid // tiles; i = tl.arange(0, BQ); on = i < tl.load(count + t); d = tl.arange(0, D)
    row = tl.load(start + t) + i; p = tl.load(pos + row, mask=on, other=-1); tab = table + tl.load(req + t) * width; kv = (h // per_kv) * D
    a = tl.load(q + (row[:, None] * heads + h) * D + d[None, :], mask=on[:, None], other=0.0)
    top = tl.zeros((BQ,), dtype=tl.float32) - 1e30; tot = tl.zeros((BQ,), dtype=tl.float32); acc = tl.zeros((BQ, D), dtype=tl.float32)
    for c0 in range(0, tl.max(p, axis=0) + 1, C):
        c = c0 + tl.arange(0, C); real = c <= tl.max(p, axis=0)
        phys = tl.load(tab + c // BS, mask=real, other=0).to(tl.int64) * BS + c % BS
        k = tl.load(Kc + phys[None, :] * (kv_heads * D) + kv + d[:, None], mask=real[None, :], other=0.0)
        s = tl.dot(a, k, allow_tf32=False).to(tl.float32) * scale
        s = tl.where(c[None, :] <= p[:, None], s, float("-inf"))
        new = tl.maximum(top, tl.max(s, axis=1)); keep = tl.exp(top - new); e = tl.exp(s - new[:, None])
        v = tl.load(Vc + phys[:, None] * (kv_heads * D) + kv + d[None, :], mask=real[:, None], other=0.0)
        acc = acc * keep[:, None] + tl.dot(e.to(Vc.dtype.element_ty), v, allow_tf32=False).to(tl.float32); tot = tot * keep + tl.sum(e, axis=1); top = new
    tl.store(out + (row[:, None] * heads + h) * D + d[None, :], (acc / tl.where(on, tot, 1.0)[:, None]).to(out.dtype.element_ty), mask=on[:, None])


def norm(x, w, eps):
    y = torch.empty_like(x); H = x.shape[1]; _norm[(len(x),)](x, w, y, H, eps, BH=triton.next_power_of_2(H), num_warps=4); return y


def gemm(x, W, b=None, dtype=None):
    """y = x W^T + b with one tile shape for every batch size"""
    M, (N, K) = len(x), W.shape; y = torch.empty(M, N, dtype=dtype or x.dtype, device=x.device)
    _gemm[(triton.cdiv(M, 32) * triton.cdiv(N, 64),)](x, W, b if b is not None else W, y, M, N, K, x.stride(0), HAS_BIAS=b is not None, BM=32, BN=64, BK=64, num_warps=4, num_stages=3)
    return y


class ExactBatch:
    """Index tensors for one step, like model.Batch, plus the tiles and block tables of the attention kernel."""
    def __init__(self, mgr, work, device):
        toks, pos, write, last, start, count, req = [], [], [], [], [], [], []
        for j, (sid, new) in enumerate(work):
            at = mgr.seqs[sid].length if sid in mgr.seqs else 0
            for o in range(0, len(new), BQ): start.append(len(toks) + o); count.append(min(BQ, len(new) - o)); req.append(j)
            write += mgr.extend(sid, len(new)); toks += new; pos += range(at, at + len(new)); last.append(len(toks) - 1)
        tabs = [mgr.seqs[sid].table for sid, _ in work]; self.width = max(map(len, tabs)); t = lambda x, d=torch.int64: torch.tensor(x, dtype=d, device=device); i32 = torch.int32
        self.tokens, self.pos, self.write, self.last = t(toks), t(pos), t(write), t(last); self.pos32 = self.pos.int()
        self.start, self.count, self.req = t(start, i32), t(count, i32), t(req, i32); self.table = t([b + [0] * (self.width - len(b)) for b in tabs], i32)


class ExactModel(Model):
    """Same weights, cache and step as Model. Only the operations that add numbers up are replaced."""
    def batch(self, work): return ExactBatch(self.mgr, work, self.device)
    def norm(self, x, w): return norm(x, w, self.cfg.eps)
    def matmul(self, x, W, b): return gemm(x, W, b)
    def head(self, x): return gemm(x, self.w["embed_tokens.weight"], dtype=torch.float32)

    def attention(self, q, l, bt):
        c = self.cfg; out = torch.empty_like(q); T = len(bt.start)
        _attention[(T * c.heads,)](q, self.K[l], self.V[l], out, bt.pos32, bt.table, bt.start, bt.count, bt.req, T, bt.width, c.heads, c.heads // c.kv_heads, c.kv_heads,
                                   c.head_dim ** -0.5, D=c.head_dim, C=CHUNK, BS=self.mgr.block_size, BQ=BQ, num_warps=4)
        return out.view(len(q), c.hidden)


class PagedModel(ExactModel):
    """NOT invariant. The strongest ordinary engine these parts allow: our attention and norm kernels, with PyTorch's own
    matmuls. Only the matmuls differ from invariant mode. It exists so that the cost of invariance is measured against a fast opponent, not a slow one."""
    matmul, head = Model.matmul, Model.head


MODES = {"standard": Model, "paged": PagedModel, "invariant": ExactModel}
