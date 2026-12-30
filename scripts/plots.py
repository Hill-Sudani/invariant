"""The README's four figures, drawn only from results/claims.json, which verify.py recomputes from the traces."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator
C = json.load(open("results/claims.json")); BLUE, ORANGE, INK, SOFT, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def figure(title, sub, size=(7.2, 3.7)):
    f, a = plt.subplots(figsize=size); f.subplots_adjust(top=0.76, left=0.13, right=0.95, bottom=0.16); a.set_axisbelow(True); a.tick_params(length=0)
    f.text(0.02, 0.945, title, fontsize=12.5, weight="bold", va="center"); f.text(0.02, 0.875, sub, fontsize=9.5, color=SOFT, va="center"); return f, a
def secs(a):
    a.set_yscale("log"); a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g} s" if v >= 1000 else f"{v:g} ms")); a.yaxis.set_minor_locator(NullLocator()); a.grid(axis="y", color=GRID, lw=1)
def line(a, x, y, c, name, dy=0): a.plot(x, y, color=c, lw=2, marker="o", ms=8, mec="white", mew=2, solid_capstyle="round", label=name)
def legend(a, n=2): a.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=n, frameon=False, fontsize=9, borderaxespad=0.1, handlelength=1.4)


def divergence():
    f, a = figure("About 1 answer in 20 depends on who else is in the batch", "Share of 512 answers (up to 64 tokens) that differ from running alone. Lines: 95% interval"); runs = [("served", "Live traffic, 8 requests/s"), ("batch64", "Batches of 64"), ("batch8", "Batches of 8")]
    for i, (k, _) in enumerate(runs):
        for m, c, d in (("standard", ORANGE, 0.17), ("invariant", BLUE, -0.17)):
            r = C[f"divergence_{m}"][k]; v, (lo, hi) = r["answers_changed_pct"], r["ci95"]; y = 2 - i + d; a.barh(y, v, 0.3, color=c, label={"standard": "Standard mode", "invariant": "Invariant mode"}[m] if not i else None)
            a.plot([lo, hi], [y, y], color=INK, lw=1.2); a.text(hi + 0.15, y, f"{v:g}%", va="center", fontsize=9.5)
    a.set_yticks([2, 1, 0], [n for _, n in runs]); a.set_xlim(0, 9); a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%")); a.grid(axis="x", color=GRID, lw=1); f.subplots_adjust(left=0.27); a.spines["bottom"].set_visible(False); legend(a); f.savefig("docs/img/divergence.png")


def cost():
    f, a = figure("Generating costs nothing extra, long prompts cost 43% more", "Median time of one step. Both modes use the same attention and normalisation kernels"); s = C["cost"]["step_ms"]; k = ["1 decode", "8 decodes", "64 decodes", "one prompt of 500", "64 decodes and a prompt of 500"]
    for m, c, d, n in (("paged", ORANGE, -0.17, "Fastest without the guarantee"), ("invariant", BLUE, 0.17, "Invariant mode")):
        a.bar([i + d for i in range(5)], [s[x][m] for x in k], 0.3, color=c, label=n); [a.text(i + d, s[x][m] + 1.5, f"{s[x][m]:.0f}", ha="center", fontsize=9) for i, x in enumerate(k)]
    a.set_xticks(range(5), ["1 answer", "8 answers", "64 answers", "Prompt of\n500 tokens", "64 answers and\nthe prompt"]); a.set_ylabel("Milliseconds"); a.set_ylim(0, 115); a.grid(axis="y", color=GRID, lw=1); a.spines["left"].set_visible(False); legend(a); f.savefig("docs/img/cost.png")


def paging():
    f, a = figure("Below 20 adapter slots, requests start to queue", "Time to first token, 256 adapters (Zipf 1.0) at 6 requests/s, by number of adapter slots on the GPU"); x = [8, 12, 16, 20, 24, 28]
    for q, c, n in ((99, ORANGE, "Slowest 1% (p99)"), (50, BLUE, "Median")): line(a, x, [C["paging_sweep"][f"s{s}_z1.0"][f"ttft_p{q}"] for s in x], c, n)
    a.axvline(20, color=SOFT, lw=1.5, ls=(0, (6, 4)), zorder=1); secs(a); a.set_ylim(60, 100000); a.text(20.3, 45000, "Predicted before measuring:\n20 slots needed", fontsize=9, color=SOFT, va="center"); a.set_xticks(x); a.set_xlabel("Adapter slots on the GPU"); legend(a); f.savefig("docs/img/paging.png")


def latency():
    f, a = figure("Continuous batching starts answering in about 0.1 s", "Median time to first token, 240 requests per point, base model, standard mode"); x = [2, 4, 6, 8]
    for s, c, n in (("hf_static", ORANGE, "Hugging Face, static batches"), ("ours", BLUE, "This engine")): y = [C["bench"][f"{s}_r{r}"]["ttft_p50"] for r in x]; line(a, x, y, c, n); a.text(8.15, y[-1], f"{y[-1] / 1000:.1f} s" if y[-1] > 1000 else f"{y[-1]:.0f} ms", va="center", fontsize=9.5)
    secs(a); a.set_ylim(50, 20000); a.set_xlim(1.7, 8.9); a.set_xticks(x); a.set_xlabel("Requests per second"); legend(a); f.savefig("docs/img/latency.png")


if __name__ == "__main__": divergence(), cost(), paging(), latency()
