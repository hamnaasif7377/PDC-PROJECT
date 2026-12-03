#!/usr/bin/env python3
import csv, statistics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def rows(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))

def med(rs, **kw):
    v = [float(r["median_ms"]) for r in rs if all(r[k] == str(x) for k, x in kw.items())]
    return statistics.median(v) if v else None

# Chart 1: original vs optimized top-down vs sequential baselines (E8)
e8 = {r["label"]: float(r["median_ms"]) for r in rows("results/e8_manual.csv")}
th = [1, 2, 4]
orig = [e8.get(f"e8_orig_t{t}") for t in th]
opt = [e8.get(f"e8_opt_t{t}") for t in th]
fig, ax = plt.subplots(figsize=(7, 4.2))
x = range(len(th)); w = 0.35
b1 = ax.bar([i - w / 2 for i in x], orig, w, label="parallel top-down (original)", color="#2E75B6")
b2 = ax.bar([i + w / 2 for i in x], opt, w, label="parallel top-down (optimized)", color="#12284C")
for b in list(b1) + list(b2):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8)
if "e8_seq" in e8:
    ax.axhline(e8["e8_seq"], color="#C0392B", ls="--", label=f"sequential top-down ({e8['e8_seq']:.1f} ms)")
if "e8_seqhybrid" in e8:
    ax.axhline(e8["e8_seqhybrid"], color="#2F855A", ls="--", label=f"sequential hybrid ({e8['e8_seqhybrid']:.1f} ms)")
ax.set_xticks(list(x)); ax.set_xticklabels([f"{t} thread" + ("s" if t > 1 else "") for t in th])
ax.set_ylabel("BFS kernel time, median (ms)"); ax.set_title("Top-down BFS, 1 rank, scale 18")
ax.legend(fontsize=8); fig.tight_layout(); fig.savefig("results/chart1_orig_vs_opt.png", dpi=150); plt.close(fig)

# Charts 2 to 4 from the main experiment file
r18 = [r for r in rows("results/results_scale18.csv") if r.get("td_variant", "orig") in ("orig", "")]
def pick(prefix, **kw):
    return med([r for r in r18 if r["label"].startswith(prefix)], **kw)

fig, ax = plt.subplots(figsize=(7, 4.2))
ths = [1, 2, 4, 8]
for name, prefix, kw, c in [("top-down, dynamic", "E3_openmp_sched", dict(dir="td", sched="dynamic"), "#2E75B6"),
                            ("top-down, static", "E3_openmp_sched", dict(dir="td", sched="static"), "#7FA6D6"),
                            ("hybrid", "E3_hybrid_np1", dict(dir="hybrid"), "#12284C")]:
    ys = [pick(prefix, ranks=1, threads=t, mode="mpi1d", **kw) for t in ths]
    ax.plot(ths, ys, marker="o", label=name, color=c)
ax.set_xticks(ths); ax.set_xlabel("OpenMP threads (1 rank)"); ax.set_ylabel("median time (ms)")
ax.set_title("OpenMP scaling, scale 18 (CPU has 4 hardware threads)"); ax.legend(); fig.tight_layout()
fig.savefig("results/chart2_openmp_scaling.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(5.5, 4))
ds = ["td", "bu", "hybrid"]
ys = [pick("E5_direction", ranks=1, threads=2, dir=d, mode="mpi1d") for d in ds]
bars = ax.bar(["top-down", "bottom-up", "hybrid"], ys, color=["#7FA6D6", "#2E75B6", "#12284C"])
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("median time (ms)"); ax.set_title("BFS direction, 1 rank x 2 threads, scale 18")
fig.tight_layout(); fig.savefig("results/chart3_direction.png", dpi=150); plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
for i, np_ in enumerate([2, 4]):
    for j, ex in enumerate(["list", "bitmap"]):
        bv = [float(r["bytes_per_bfs"]) for r in r18 if r["label"].startswith("E4_list_vs_bitmap") and r["ranks"] == str(np_) and r["exchange"] == ex]
        ax.bar(i + (j - 0.5) * 0.35, statistics.median(bv) / 1e6 if bv else 0, 0.35,
               color=["#7FA6D6", "#12284C"][j], label=ex if i == 0 else None)
ax.set_xticks([0, 1]); ax.set_xticklabels(["2 ranks", "4 ranks"]); ax.set_ylabel("MB sent per BFS")
ax.set_title("Bottom-up frontier exchange: list vs bitmap"); ax.legend(); fig.tight_layout()
fig.savefig("results/chart4_list_vs_bitmap_bytes.png", dpi=150); plt.close(fig)
print("wrote 4 charts in results/")
