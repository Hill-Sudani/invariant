"""Is 'pad every batch to at least 2 rows' enough? Count distinct bit patterns of ONE row across batch
sizes and positions, with and without M=1. If excluding M=1 leaves one class, custom kernels are not needed."""
import json, torch
from probes.gemm_invariance import SHAPES, BATCHES, triton_mm
from invariant.trace import tensor_sha
res = []
for dt in (torch.float16, torch.bfloat16):
    for name, (K, N) in SHAPES.items():
        torch.manual_seed(1)
        w = (torch.randn(K, N, device="cuda") * 0.03).to(dt); pool = torch.randn(256, K, device="cuda").to(dt)
        p = torch.randn(K, device="cuda").to(dt)
        for impl, f in (("torch", lambda x: x @ w), ("triton_fixed", lambda x: triton_mm(x, w))):
            cls, reps = {}, set()
            for M in BATCHES:
                for pos in sorted({0, M // 2, M - 1}):
                    x = pool[:M].clone(); x[pos] = p
                    h = {tensor_sha(f(x)[pos].float()) for _ in range(3)}   # 3 reruns: run-to-run determinism
                    reps.add(len(h)); cls[(M, pos)] = min(h)
            row = dict(dtype=str(dt), shape=name, impl=impl, classes_all=len(set(cls.values())),
                       classes_M_ge_2=len({v for (m, _), v in cls.items() if m > 1}),
                       position_dependent_M=sorted({m for (m, _) in cls if len({v for (a, _), v in cls.items() if a == m}) > 1}),
                       rerun_stable=reps == {1})
            res.append(row); print(row, flush=True)
json.dump(res, open("results/probes/hash_classes.json", "w"), indent=1)
