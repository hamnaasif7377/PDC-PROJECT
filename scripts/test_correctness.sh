#!/usr/bin/env bash
# Correctness tests:  (1) hand-checked 12-vertex graph  (2) random Kronecker graph vs sequential BFS
# Run from the project root:  make && bash scripts/test_correctness.sh
MPIRUN="mpirun --oversubscribe --bind-to none --allow-run-as-root"
BIN=./pdc_bfs
pass=0; fail=0
EXPECT=$(cat data/tiny12_levels_root0.txt)

check_tiny() {   # args: ranks then program args
  local np=$1; shift
  out=$($MPIRUN -np $np $BIN --graph data/tiny12.txt --root 0 --print-levels "$@" 2>&1)
  got=$(echo "$out" | grep '^LEVELS:' | sed 's/^LEVELS: //')
  if [ "$got" == "$EXPECT" ]; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL tiny np=$np $*"; echo "$out" | tail -3; fi
}
check_rand() {
  local np=$1; shift
  if $MPIRUN -np $np $BIN --validate "$@" >/tmp/pdc_out.txt 2>&1; then pass=$((pass+1)); else fail=$((fail+1)); echo "FAIL random np=$np $*"; tail -5 /tmp/pdc_out.txt; fi
}

if [ "${FAST:-0}" = "1" ]; then
  check_tiny 1 --mode seq --reps 1
  check_tiny 1 --mode seqhybrid --reps 1
  check_tiny 4 --mode mpi1d --dir hybrid --exchange bitmap --reorder full --threads 2 --reps 1
  check_tiny 4 --mode mpi2d --grid 2x2 --reorder none --reps 1
  check_rand 1 --mode seq --scale 12 --roots 3 --reps 1
  check_rand 4 --mode mpi1d --dir hybrid --exchange bitmap --reorder full --sched dynamic --threads 4 --scale 12 --roots 3 --reps 1
  check_rand 4 --mode mpi2d --grid 2x2 --scale 12 --roots 3 --threads 2 --reps 1
  echo "FAST TOTAL: pass=$pass fail=$fail"
  if [ $fail -eq 0 ]; then echo "ALL TESTS PASSED"; exit 0; else echo "SOME TESTS FAILED"; exit 1; fi
fi

echo "== tiny 12-vertex graph (expected levels: $EXPECT) =="
check_tiny 1 --mode seq
check_tiny 1 --mode seqhybrid
for np in 1 2 4; do
  for dir in td bu hybrid; do
    for ex in list bitmap; do
      for ro in none zero full; do
        check_tiny $np --mode mpi1d --dir $dir --exchange $ex --reorder $ro --threads 2
      done
    done
  done
done
check_tiny 4 --mode mpi2d --grid 2x2 --reorder none
check_tiny 4 --mode mpi2d --grid 2x2 --reorder full
check_tiny 4 --mode mpi2d --grid 1x4
check_tiny 4 --mode mpi2d --grid 4x1
check_tiny 2 --mode mpi2d --grid 1x2
echo "== tiny graph optimized top-down variant =="
for np in 1 2 4; do
  for th in 1 2 4; do
    check_tiny $np --mode mpi1d --dir td --td-variant opt --threads $th
  done
done
echo "tiny graph: pass=$pass fail=$fail"

echo "== random Kronecker graphs (scale 12) validated against sequential BFS =="
check_rand 1 --mode seq --scale 12 --roots 3
check_rand 1 --mode seqhybrid --scale 12 --roots 3
for np in 1 2 4; do
  for dir in td bu hybrid; do
    for ro in none zero full; do
      for sc in static dynamic; do
        check_rand $np --mode mpi1d --dir $dir --exchange bitmap --reorder $ro --sched $sc --threads 4 --scale 12 --roots 3
      done
    done
  done
  check_rand $np --mode mpi1d --dir hybrid --exchange list --scale 12 --roots 3 --threads 2
done
check_rand 4 --mode mpi2d --grid 2x2 --scale 12 --roots 3 --threads 2
check_rand 4 --mode mpi2d --grid 2x2 --scale 12 --roots 3 --reorder full --sched dynamic --threads 2
check_rand 6 --mode mpi2d --grid 2x3 --scale 12 --roots 2
check_rand 4 --mode mpi2d --grid 1x4 --scale 12 --roots 2
echo "== random Kronecker graphs optimized top-down variant =="
for np in 1 2 4; do
  for th in 1 2 4; do
    check_rand $np --mode mpi1d --dir td --td-variant opt --threads $th --scale 12 --roots 3
  done
done
echo "TOTAL: pass=$pass fail=$fail"
[ $fail -eq 0 ] && echo "ALL TESTS PASSED" || { echo "SOME TESTS FAILED"; exit 1; }
