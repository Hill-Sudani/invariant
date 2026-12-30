"""Night-1 go/no-go probe.

Question 1: on this GPU, do the bits of one row of an fp16 matmul depend on how many
            other rows share the batch, or on which position the row sits at?
Question 2: does a single fixed-tile Triton GEMM without split-K remove that dependence?
Question 3: what does it cost?

Shapes are the real Qwen2.5-0.5B ones. Writes results/probes/gemm_invariance.json.
"""
import json, platform, subprocess, sys, time
import torch, triton, triton.language as tl

DEV = "cuda"
SHAPES = {                      # name: (K = in_features, N = out_features)
    "attn_q/o": (896, 896), "attn_k/v": (896, 128),
    "mlp_up/gate": (896, 4864), "mlp_down": (4864, 896),
    "lora_shrink": (896, 16), "lora_shrink_down": (4864, 16), "lora_expand_up": (16, 4864),
}
BATCHES = [1, 2, 3, 4, 7, 8, 16, 31, 32, 33, 64, 128, 256]


@triton.jit
def _gemm(a, b, c, M, N, K, sam, sbk, scm,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid = tl.program_id(0)
    nn = tl.cdiv(N, BN)
    m = (pid // nn) * BM + tl.arange(0, BM)
    n = (pid % nn) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):   # always ascending K, always the same tile: fixed reduction order
        k = k0 + tl.arange(0, BK)
        x = tl.load(a + m[:, None] * sam + k[None, :], mask=(m[:, None] < M) & (k[None, :] < K), other=0.0)
        w = tl.load(b + k[:, None] * sbk + n[None, :], mask=(k[:, None] < K) & (n[None, :] < N), other=0.0)
        acc = tl.dot(x, w, acc)
    tl.store(c + m[:, None] * scm + n[None, :], acc.to(c.dtype.element_ty),
             mask=(m[:, None] < M) & (n[None, :] < N))


def triton_mm(x, w, BM=32, BN=64, BK=64):
    M, K = x.shape; N = w.shape[1]
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    BN = min(BN, max(16, triton.next_power_of_2(N)))
    BK = min(BK, max(16, triton.next_power_of_2(K)))
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN),)
    _gemm[grid](x, w, out, M, N, K, x.stride(0), w.stride(0), out.stride(0),
                BM=BM, BN=BN, BK=BK, num_warps=4, num_stages=3)
    return out


def timeit(f, n=200):
    for _ in range(20): f()
    torch.cuda.synchronize(); t = time.perf_counter()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.perf_counter() - t) / n * 1e6


def main():
    torch.manual_seed(0)
    out = {"env": {"torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
                   "gpu": torch.cuda.get_device_name(0), "platform": platform.platform()}, "rows": []}
    for name, (K, N) in SHAPES.items():
        w = (torch.randn(K, N, device=DEV) * 0.03).half()
        pool = torch.randn(256, K, device=DEV).half()
        probes = torch.randn(8, K, device=DEV).half()      # 8 independent probe rows
        for impl, f in (("torch", lambda x: x @ w), ("triton_fixed", lambda x: triton_mm(x, w))):
            ref = torch.cat([f(p[None]) for p in probes])   # each probe alone
            bad, total, worst, by_m = 0, 0, 0.0, {}
            for M in BATCHES:
                for pos in sorted({0, M // 2, M - 1}):
                    for i, p in enumerate(probes):
                        x = pool[:M].clone(); x[pos] = p
                        y = f(x)[pos]
                        diff = not torch.equal(y.view(torch.int16), ref[i].view(torch.int16))
                        bad += diff; total += 1
                        by_m[M] = by_m.get(M, 0) + int(diff)
                        worst = max(worst, (y.float() - ref[i].float()).abs().max().item())
            exact = (probes.double() @ w.double())
            err = (ref.double() - exact).abs().max().item()
            row = {"shape": name, "K": K, "N": N, "impl": impl, "mismatch": int(bad), "total": total,
                   "max_abs_diff": worst, "max_err_vs_fp64": err, "mismatch_by_M": by_m,
                   "us": {str(M): round(timeit(lambda: f(pool[:M])), 1) for M in (1, 8, 64, 256)}}
            out["rows"].append(row)
            print(f"{name:17s} {impl:13s} mismatch {bad:3d}/{total}  max|d| {worst:.2e}  us {row['us']}", flush=True)
    json.dump(out, open("results/probes/gemm_invariance.json", "w"), indent=1)


if __name__ == "__main__":
    main()
