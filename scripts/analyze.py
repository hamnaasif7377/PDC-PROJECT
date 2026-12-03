#!/usr/bin/env python3
import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

SCALING_COLUMNS = [
    "baseline", "label", "mode", "dir", "exchange", "reorder", "sched",
    "td_variant", "scale", "ranks", "threads", "median_ms", "speedup",
    "efficiency", "gteps", "bytes_per_bfs",
]

ALGORITHM_COLUMNS = [
    "baseline", "label", "mode", "dir", "exchange", "reorder", "sched",
    "td_variant", "scale", "ranks", "threads", "median_ms", "speedup_vs_td",
    "gteps", "bytes_per_bfs",
]

TD_VARIANT_COLUMNS = [
    "baseline", "label", "mode", "dir", "td_variant", "exchange", "reorder",
    "sched", "scale", "ranks", "threads", "median_ms", "speedup_vs_orig",
    "gteps", "bytes_per_bfs",
]


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def as_float(row, key):
    try:
        value = float(row.get(key, ""))
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return value


def as_int(row, key):
    value = as_float(row, key)
    if value is None:
        return None
    return int(value)


def fmt(value, digits):
    if value is None:
        return "nan"
    return f"{value:.{digits}f}"


def field(row, key):
    return (row.get(key) or "").strip()


def variant(row):
    return field(row, "td_variant") or "orig"


def scaling_key(row):
    return (
        field(row, "mode"), field(row, "dir"), field(row, "exchange"),
        field(row, "reorder"), field(row, "sched"), field(row, "scale"),
        variant(row),
    )


def algorithm_key(row):
    return (
        field(row, "mode"), field(row, "scale"), field(row, "ranks"),
        field(row, "threads"), field(row, "exchange"), field(row, "reorder"),
        field(row, "sched"), variant(row),
    )


def variant_key(row):
    return (
        field(row, "mode"), field(row, "dir"), field(row, "exchange"),
        field(row, "reorder"), field(row, "sched"), field(row, "scale"),
        field(row, "ranks"), field(row, "threads"),
    )


def print_table(columns, rows):
    if not rows:
        print("  ".join(columns))
        return
    widths = {}
    for name in columns:
        widths[name] = max([len(name)] + [len(str(row[name])) for row in rows])
    print("  ".join(name.ljust(widths[name]) for name in columns))
    for row in rows:
        print("  ".join(str(row[name]).ljust(widths[name]) for name in columns))


def write_csv(path, columns, rows):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(
        description="Generate scaling, algorithm and top-down variant tables from a pdc_bfs CSV."
    )
    parser.add_argument("csv", help="results CSV written by pdc_bfs --csv")
    parser.add_argument("--outdir", help="directory for output CSV files")
    args = parser.parse_args()

    path = Path(args.csv)
    try:
        rows = read_rows(path)
    except OSError as exc:
        print(f"cannot read {path}: {exc}", file=sys.stderr)
        return 1
    if not rows:
        print(f"no rows in {path}", file=sys.stderr)
        return 1

    baselines = {}
    for row in rows:
        if as_int(row, "ranks") != 1 or as_int(row, "threads") != 1:
            continue
        baselines.setdefault(scaling_key(row), row)

    scaling_rows = []
    scaling_skipped = 0
    for row in rows:
        base = baselines.get(scaling_key(row))
        t_base = as_float(base, "median_ms") if base is not None else None
        t_row = as_float(row, "median_ms")
        ranks = as_int(row, "ranks")
        threads = as_int(row, "threads")
        if base is None or t_base is None or t_row is None or t_base <= 0.0 or t_row <= 0.0:
            scaling_skipped += 1
            continue
        if ranks is None or threads is None or ranks < 1 or threads < 1:
            scaling_skipped += 1
            continue
        speedup = t_base / t_row
        efficiency = speedup / (ranks * threads)
        scaling_rows.append({
            "baseline": field(base, "label"),
            "label": field(row, "label"),
            "mode": field(row, "mode"),
            "dir": field(row, "dir"),
            "exchange": field(row, "exchange"),
            "reorder": field(row, "reorder"),
            "sched": field(row, "sched"),
            "td_variant": variant(row),
            "scale": field(row, "scale"),
            "ranks": ranks,
            "threads": threads,
            "median_ms": t_row,
            "speedup": speedup,
            "efficiency": efficiency,
            "gteps": as_float(row, "gteps"),
            "bytes_per_bfs": as_float(row, "bytes_per_bfs"),
        })

    groups = defaultdict(list)
    for row in rows:
        if field(row, "mode") != "mpi1d":
            continue
        groups[algorithm_key(row)].append(row)

    algorithm_rows = []
    algorithm_skipped = 0
    for group in groups.values():
        dirs = {field(row, "dir") for row in group}
        if len(dirs) < 2 or "td" not in dirs:
            algorithm_skipped += len(group)
            continue
        base = next((row for row in group if field(row, "dir") == "td"), None)
        t_base = as_float(base, "median_ms") if base is not None else None
        if t_base is None or t_base <= 0.0:
            algorithm_skipped += len(group)
            continue
        for row in group:
            t_row = as_float(row, "median_ms")
            if t_row is None or t_row <= 0.0:
                algorithm_skipped += 1
                continue
            algorithm_rows.append({
                "baseline": field(base, "label"),
                "label": field(row, "label"),
                "mode": field(row, "mode"),
                "dir": field(row, "dir"),
                "exchange": field(row, "exchange"),
                "reorder": field(row, "reorder"),
                "sched": field(row, "sched"),
                "td_variant": variant(row),
                "scale": field(row, "scale"),
                "ranks": as_int(row, "ranks"),
                "threads": as_int(row, "threads"),
                "median_ms": t_row,
                "speedup_vs_td": t_base / t_row,
                "gteps": as_float(row, "gteps"),
                "bytes_per_bfs": as_float(row, "bytes_per_bfs"),
            })

    variant_groups = defaultdict(list)
    for row in rows:
        variant_groups[variant_key(row)].append(row)

    variant_rows = []
    variant_skipped = 0
    for group in variant_groups.values():
        variants = {variant(row) for row in group}
        if len(variants) < 2 or "orig" not in variants:
            variant_skipped += len(group)
            continue
        base = next((row for row in group if variant(row) == "orig"), None)
        t_base = as_float(base, "median_ms") if base is not None else None
        if t_base is None or t_base <= 0.0:
            variant_skipped += len(group)
            continue
        for row in group:
            t_row = as_float(row, "median_ms")
            if t_row is None or t_row <= 0.0:
                variant_skipped += 1
                continue
            variant_rows.append({
                "baseline": field(base, "label"),
                "label": field(row, "label"),
                "mode": field(row, "mode"),
                "dir": field(row, "dir"),
                "td_variant": variant(row),
                "exchange": field(row, "exchange"),
                "reorder": field(row, "reorder"),
                "sched": field(row, "sched"),
                "scale": field(row, "scale"),
                "ranks": as_int(row, "ranks"),
                "threads": as_int(row, "threads"),
                "median_ms": t_row,
                "speedup_vs_orig": t_base / t_row,
                "gteps": as_float(row, "gteps"),
                "bytes_per_bfs": as_float(row, "bytes_per_bfs"),
            })

    scaling_display = []
    for row in scaling_rows:
        scaling_display.append({
            "baseline": row["baseline"],
            "label": row["label"],
            "mode": row["mode"],
            "dir": row["dir"],
            "exchange": row["exchange"],
            "reorder": row["reorder"],
            "sched": row["sched"],
            "td_variant": row["td_variant"],
            "scale": row["scale"],
            "ranks": str(row["ranks"]),
            "threads": str(row["threads"]),
            "median_ms": fmt(row["median_ms"], 3),
            "speedup": fmt(row["speedup"], 3),
            "efficiency": fmt(row["efficiency"], 3),
            "gteps": fmt(row["gteps"], 4),
            "bytes_per_bfs": fmt(row["bytes_per_bfs"], 0),
        })

    algorithm_display = []
    for row in algorithm_rows:
        algorithm_display.append({
            "baseline": row["baseline"],
            "label": row["label"],
            "mode": row["mode"],
            "dir": row["dir"],
            "exchange": row["exchange"],
            "reorder": row["reorder"],
            "sched": row["sched"],
            "td_variant": row["td_variant"],
            "scale": row["scale"],
            "ranks": str(row["ranks"]),
            "threads": str(row["threads"]),
            "median_ms": fmt(row["median_ms"], 3),
            "speedup_vs_td": fmt(row["speedup_vs_td"], 3),
            "gteps": fmt(row["gteps"], 4),
            "bytes_per_bfs": fmt(row["bytes_per_bfs"], 0),
        })

    variant_display = []
    for row in variant_rows:
        variant_display.append({
            "baseline": row["baseline"],
            "label": row["label"],
            "mode": row["mode"],
            "dir": row["dir"],
            "td_variant": row["td_variant"],
            "exchange": row["exchange"],
            "reorder": row["reorder"],
            "sched": row["sched"],
            "scale": row["scale"],
            "ranks": str(row["ranks"]),
            "threads": str(row["threads"]),
            "median_ms": fmt(row["median_ms"], 3),
            "speedup_vs_orig": fmt(row["speedup_vs_orig"], 3),
            "gteps": fmt(row["gteps"], 4),
            "bytes_per_bfs": fmt(row["bytes_per_bfs"], 0),
        })

    print("Scaling efficiency (baseline: same mode/dir/exchange/reorder/sched with ranks=1, threads=1)")
    print_table(SCALING_COLUMNS, scaling_display)
    if scaling_skipped:
        print(f"skipped {scaling_skipped} scaling rows without a matching 1x1 baseline")
    print()
    print("Algorithm comparison (td vs bu vs hybrid at the same ranks, threads and config)")
    print_table(ALGORITHM_COLUMNS, algorithm_display)
    if algorithm_skipped:
        print(f"skipped {algorithm_skipped} algorithm rows without a comparable td group")
    print()
    print("Top-down variant comparison (orig vs opt at the same ranks, threads and config)")
    print_table(TD_VARIANT_COLUMNS, variant_display)
    if variant_skipped:
        print(f"skipped {variant_skipped} top-down variant rows without a comparable orig group")

    outdir = Path(args.outdir) if args.outdir else path.parent
    outdir.mkdir(parents=True, exist_ok=True)
    scaling_path = outdir / f"{path.stem}_scaling.csv"
    algorithm_path = outdir / f"{path.stem}_algorithm.csv"
    variant_path = outdir / f"{path.stem}_td_variant.csv"
    write_csv(scaling_path, SCALING_COLUMNS, scaling_rows)
    write_csv(algorithm_path, ALGORITHM_COLUMNS, algorithm_rows)
    write_csv(variant_path, TD_VARIANT_COLUMNS, variant_rows)
    print(f"wrote {scaling_path}")
    print(f"wrote {algorithm_path}")
    print(f"wrote {variant_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
