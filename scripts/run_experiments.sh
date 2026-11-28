#!/usr/bin/env bash
# Runs all experiments and appends to results/results_scaleS.csv
# Usage:  SCALE=18 ROOTS=8 bash scripts/run_experiments.sh
# (SCALE=20 is ~1M vertices / 16M edges. Start small, e.g. SCALE=16, to check everything works.)
SCALE=${SCALE:-18}; ROOTS=${ROOTS:-8}; REPEAT_LABEL=${LABEL_PREFIX:-}
OUT=results/results_scale${SCALE}.csv
mkdir -p results
MPIRUN="mpirun --oversubscribe --bind-to none --allow-run-as-root"
run() { local np=$1; shift; echo ">> np=$np $*"; $MPIRUN -np $np ./pdc_bfs --scale $SCALE --roots $ROOTS --csv $OUT "$@" | grep -E "SUMMARY|FAIL"; }

echo "### E1 baseline"
run 1 --mode seq --label ${REPEAT_LABEL}E1_baseline

echo "### E2 MPI scaling (1 thread per rank, top-down)"
for np in 1 2 4; do run $np --mode mpi1d --dir td --threads 1 --label ${REPEAT_LABEL}E2_mpi_scaling; done

echo "### E3 OpenMP scaling and scheduling (1 rank, top-down)"
for th in 1 2 4 8; do for sc in static dynamic; do
  run 1 --mode mpi1d --dir td --threads $th --sched $sc --label ${REPEAT_LABEL}E3_openmp_sched
done; done

echo "### E4 frontier exchange: vertex list vs bitmap (bottom-up, bytes + time)"
for np in 2 4; do for ex in list bitmap; do
  run $np --mode mpi1d --dir bu --exchange $ex --threads 2 --label ${REPEAT_LABEL}E4_list_vs_bitmap
done; done

echo "### E5 direction: top-down vs bottom-up vs hybrid"
for np in 1 4; do for d in td bu hybrid; do
  run $np --mode mpi1d --dir $d --exchange bitmap --threads 2 --label ${REPEAT_LABEL}E5_direction
done; done

echo "### E6 vertex reordering (none / zero-degree removal / full)"
for ro in none zero full; do
  run 4 --mode mpi1d --dir td --reorder $ro --threads 2 --label ${REPEAT_LABEL}E6_reorder_td
  run 4 --mode mpi1d --dir hybrid --exchange bitmap --reorder $ro --threads 2 --label ${REPEAT_LABEL}E6_reorder_hybrid
done

echo "### E7 1-D versus 2-D partitioning (top-down, 4 ranks)"
run 4 --mode mpi1d --dir td --threads 2 --label ${REPEAT_LABEL}E7_1d_vs_2d
run 4 --mode mpi2d --grid 2x2 --threads 2 --label ${REPEAT_LABEL}E7_1d_vs_2d
run 4 --mode mpi2d --grid 1x4 --threads 2 --label ${REPEAT_LABEL}E7_1d_vs_2d

echo "done -> $OUT"
