#!/usr/bin/env bash
# Runs all experiments and appends to results/results_scaleS.csv
# Usage:  SCALE=18 ROOTS=8 REPEAT=3 bash scripts/run_experiments.sh
# REPEAT is the number of separate runs per configuration.
set -euo pipefail
SCALE=${SCALE:-18}; ROOTS=${ROOTS:-8}; REPEAT=${REPEAT:-3}; SCALE18=${SCALE18:-18}; SCALE20=${SCALE20:-20}
case "$REPEAT" in ''|*[!0-9]*) REPEAT=3;; esac
[ "$REPEAT" -ge 1 ] || REPEAT=3
REPEAT_LABEL=${LABEL_PREFIX:-}
OUT=results/results_scale${SCALE}.csv
mkdir -p results
MPIRUN="mpirun --oversubscribe --bind-to none --allow-run-as-root --mca mpi_yield_when_idle 1"

{
  echo "# system info"
  date
  echo
  echo "## nproc"
  nproc 2>/dev/null || true
  echo
  echo "## lscpu summary"
  lscpu 2>/dev/null | grep -E '^(Architecture|CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|NUMA node\(s\)|Model name|CPU max MHz|CPU min MHz|L1d cache|L1i cache|L2 cache|L3 cache):' || true
  echo
  echo "## mpirun --version"
  mpirun --version 2>&1 || true
} > results/system_info.txt

ensure_csv() {
  local out=$1
  if [ -f "$out" ] && ! head -n 1 "$out" | grep -q 'td_variant'; then
    local legacy="${out%.csv}_legacy_$(date +%Y%m%d_%H%M%S).csv"
    mv "$out" "$legacy"
    echo "moved legacy CSV without td_variant to $legacy"
  fi
}

ensure_csv "results/results_scale${SCALE}.csv"
ensure_csv "results/results_scale${SCALE18}.csv"
ensure_csv "results/results_scale${SCALE20}.csv"

run() {
  local label=$1 scale=$2 np=$3
  shift 3
  local out="results/results_scale${scale}.csv"
  for rep in $(seq 1 "$REPEAT"); do
    local validate_arg=""
    [ "$rep" -eq 1 ] && validate_arg="--validate"
    echo ">> np=$np rep=$rep scale=$scale $*"
    $MPIRUN -np "$np" ./pdc_bfs --scale "$scale" --roots "$ROOTS" --reps 1 --csv "$out" $validate_arg "$@" --label "${REPEAT_LABEL}${label}_r${rep}" | grep -E "SUMMARY|FAIL"
  done
}

echo "### E1 baseline"
run E1_baseline "$SCALE" 1 --mode seq

echo "### E2 MPI scaling (1 thread per rank, top-down)"
for np in 1 2 4; do run E2_mpi_scaling "$SCALE" $np --mode mpi1d --dir td --threads 1; done

echo "### E3 OpenMP scaling and scheduling (1 rank, top-down)"
for th in 1 2 4 8; do for sc in static dynamic; do
  run E3_openmp_sched "$SCALE" 1 --mode mpi1d --dir td --threads $th --sched $sc
done; done

echo "### E3 hybrid OpenMP scaling (1 rank, hybrid bitmap)"
for th in 1 2 4 8; do
  run E3_hybrid_np1 "$SCALE" 1 --mode mpi1d --dir hybrid --exchange bitmap --threads $th
done

echo "### E4 frontier exchange: vertex list vs bitmap (bottom-up, bytes + time)"
for np in 2 4; do for ex in list bitmap; do
  run E4_list_vs_bitmap "$SCALE" $np --mode mpi1d --dir bu --exchange $ex --threads 2
done; done

echo "### E5 direction: top-down vs bottom-up vs hybrid"
for np in 1 4; do for d in td bu hybrid; do
  run E5_direction "$SCALE" $np --mode mpi1d --dir $d --exchange bitmap --threads 2
done; done

echo "### E6 vertex reordering (none / zero-degree removal / full)"
for ro in none zero full; do
  run E6_reorder_td "$SCALE" 4 --mode mpi1d --dir td --reorder $ro --threads 2
  run E6_reorder_hybrid "$SCALE" 4 --mode mpi1d --dir hybrid --exchange bitmap --reorder $ro --threads 2
done

echo "### E7 1-D versus 2-D partitioning (top-down, 4 ranks)"
run E7_1d_vs_2d "$SCALE" 4 --mode mpi1d --dir td --threads 2
run E7_1d_vs_2d "$SCALE" 4 --mode mpi2d --grid 2x2 --threads 2
run E7_1d_vs_2d "$SCALE" 4 --mode mpi2d --grid 1x4 --threads 2

echo "### E8 top-down orig versus opt (scale 18)"
for np in 1 2; do
  if [ "$np" -eq 1 ]; then threads="1 2 4"; else threads="1 2"; fi
  for th in $threads; do
    for v in orig opt; do
      run "E8_td_${v}" "$SCALE18" "$np" --mode mpi1d --dir td --td-variant "$v" --threads "$th"
    done
  done
done

echo "### E9 scale 20 MPI scaling (1 thread per rank, top-down)"
for np in 1 2 4; do run E9_scale20 "$SCALE20" $np --mode mpi1d --dir td --threads 1; done

echo "done -> $OUT, results/results_scale${SCALE18}.csv, and results/results_scale${SCALE20}.csv"
