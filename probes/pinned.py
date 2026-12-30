"""How much host memory can WSL2 pin, and what is the PCIe bandwidth at adapter size (17.6 MB)?"""
import json, time, torch
MB = 1 << 20
torch.cuda.init(); res = {}
blocks, tot = [], 0
try:
    while tot < 5 * 1024:
        blocks.append(torch.empty(256 * MB, dtype=torch.uint8).pin_memory()); tot += 256
except Exception as e:
    res["pin_stop"] = str(e)[:200]
res["pinned_mb"] = tot
n = 8_798_208 * 2
dst = torch.empty(n, dtype=torch.uint8, device="cuda")
def bw(src, nb):
    ts = []
    for _ in range(40):
        torch.cuda.synchronize(); t = time.perf_counter(); dst.copy_(src, non_blocking=nb); torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    ts.sort(); return {"p50_ms": ts[20] * 1e3, "p99_ms": ts[-1] * 1e3, "GBps": n / ts[20] / 1e9}
if blocks: res["pinned"] = bw(blocks[0][:n], True)
res["pageable"] = bw(torch.ones(n, dtype=torch.uint8), False)
res["free_total"] = torch.cuda.mem_get_info()
print(json.dumps(res, indent=1)); json.dump(res, open("results/probes/pinned.json", "w"), indent=1)
