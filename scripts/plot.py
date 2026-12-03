#!/usr/bin/env python3
import argparse
import csv
import math
import sys
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib is not installed; skipping plots. Install it with: python3 -m pip install matplotlib", file=sys.stderr)
    sys.exit(0)


def as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def bar_chart(labels, values, title, ylabel, path, color):
    width = max(8.0, 0.7 * len(labels))
    fig, ax = plt.subplots(figsize=(width, 5.0))
    bars = ax.bar(range(len(labels)), values, color=color)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.axhline(1.0, color="0.5", linestyle="--", linewidth=1.0)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height(),
                f"{value:.2f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot speedup and efficiency from an analyze.py scaling CSV."
    )
    parser.add_argument("csv", help="scaling CSV written by scripts/analyze.py")
    parser.add_argument("--outdir", default="results", help="directory for PNG files")
    args = parser.parse_args()

    try:
        rows = read_rows(args.csv)
    except OSError as exc:
        print(f"cannot read {args.csv}: {exc}", file=sys.stderr)
        return 1
    if not rows:
        print(f"no rows in {args.csv}", file=sys.stderr)
        return 1

    labels = []
    speedups = []
    efficiencies = []
    for i, row in enumerate(rows, start=1):
        speedup = as_float(row.get("speedup"))
        efficiency = as_float(row.get("efficiency"))
        if speedup is None or efficiency is None:
            continue
        if not math.isfinite(speedup) or not math.isfinite(efficiency):
            continue
        labels.append(row.get("label") or f"row{i}")
        speedups.append(speedup)
        efficiencies.append(efficiency)
    if not labels:
        print("no rows with speedup and efficiency columns", file=sys.stderr)
        return 1

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    speedup_path = outdir / "speedup.png"
    efficiency_path = outdir / "efficiency.png"
    bar_chart(labels, speedups, "BFS speedup", "Speedup (T_serial / T_parallel)",
              speedup_path, "#2b6cb0")
    bar_chart(labels, efficiencies, "BFS efficiency", "Efficiency (S / (ranks * threads))",
              efficiency_path, "#2f855a")
    print(f"wrote {speedup_path}")
    print(f"wrote {efficiency_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
