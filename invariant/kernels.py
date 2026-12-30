"""Triton kernels for LoRA. One GPU call serves rows that use different adapters.

A step is cut into tiles: up to BM rows that share one adapter. `perm` lists the rows, tile t covers
perm[start[t] : start[t] + count[t]] and uses slot[t]. No split-K: each row is summed over K in ascending order.
"""
import torch, triton, triton.language as tl
BM = 16


@triton.jit
def _shrink(x, A, h, perm, start, count, slot, scale, K, R, sx, sA, sh, tiles, BM: tl.constexpr, BK: tl.constexpr):
    """h[row, module * R + r] = scale * sum over k of x[row, k] * A[slot, module * R + r, k]"""
    pid = tl.program_id(0); t = pid % tiles; mod = pid // tiles
    i = tl.arange(0, BM); on = i < tl.load(count + t); s = tl.load(slot + t)
    rows = tl.load(perm + tl.load(start + t) + i, mask=on, other=0); r = mod * R + tl.arange(0, 16)
    acc = tl.zeros((BM, 16), dtype=tl.float32); Ap = A + s.to(tl.int64) * sA
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        a = tl.load(x + rows[:, None] * sx + k[None, :], mask=on[:, None] & (k[None, :] < K), other=0.0)
        b = tl.load(Ap + r[None, :] * K + k[:, None], mask=k[:, None] < K, other=0.0)
        acc = tl.dot(a, b, acc, allow_tf32=False)
    tl.store(h + rows[:, None] * sh + r[None, :], (acc * tl.load(scale + s)).to(h.dtype.element_ty), mask=on[:, None])


@triton.jit
def _expand(h, B, y, perm, start, count, slot, N, R, edge0, edge1, sh, sB, sy, tiles, BM: tl.constexpr, BN: tl.constexpr):
    """y[row, n] += sum over r of h[row, module(n) * R + r] * B[slot, n, r]. Columns of the fused modules start at 0, edge0, edge1."""
    pid = tl.program_id(0); t = pid % tiles; n0 = (pid // tiles) * BN
    mod = (n0 >= edge0).to(tl.int32) + (n0 >= edge1).to(tl.int32)
    i = tl.arange(0, BM); on = i < tl.load(count + t); s = tl.load(slot + t); n = n0 + tl.arange(0, BN); r = tl.arange(0, 16)
    rows = tl.load(perm + tl.load(start + t) + i, mask=on, other=0)
    a = tl.load(h + rows[:, None] * sh + (mod * R + r)[None, :], mask=on[:, None], other=0.0)
    b = tl.load(B + s.to(tl.int64) * sB + n[None, :] * R + r[:, None], mask=n[None, :] < N, other=0.0)
    d = tl.dot(a, b, allow_tf32=False).to(tl.float32); p = y + rows[:, None] * sy + n[None, :]; m = on[:, None] & (n[None, :] < N)
    tl.store(p, (tl.load(p, mask=m, other=0.0).to(tl.float32) + d).to(y.dtype.element_ty), mask=m)


def lora_add(y, x, A, B, scale, edges, tiles):
    """y += scale * B (A x) in place. A: [slots, modules * 16, K], B: [slots, N, 16], edges: first column of modules 1, 2."""
    perm, start, count, slot = tiles; T, S = len(start), A.shape[0]; K, N, RM = A.shape[2], B.shape[1], A.shape[1]
    h = torch.empty(x.shape[0], RM, dtype=x.dtype, device=x.device); e0, e1 = (*edges, N, N)[:2]
    _shrink[(T * (RM // 16),)](x, A, h, perm, start, count, slot, scale, K, 16, x.stride(0), A.stride(0), RM, T, BM=BM, BK=64, num_warps=4)
    _expand[(T * triton.cdiv(N, 64),)](h, B, y, perm, start, count, slot, N, 16, e0, e1, RM, B.stride(0), y.stride(0), T, BM=BM, BN=64, num_warps=4)
    return y
