#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

MPIRUN="mpirun --oversubscribe --bind-to none --allow-run-as-root"

echo "=== Step 1: make test summary ==="
timeout 30s bash -c 'set -o pipefail; FAST=1 make test 2>&1 | grep -E "FAST TOTAL:|ALL TESTS PASSED|SOME TESTS FAILED"'

echo
echo "=== Step 2: tiny12 levels ==="
timeout 30s ./pdc_bfs --graph data/tiny12.txt --mode seq --root 0 --print-levels

echo
echo "=== Step 3: sequential, scale 16, 4 roots ==="
timeout 30s ./pdc_bfs --mode seq --scale 16 --roots 4 --validate

echo
echo "=== Step 4: mpi1d, 4 ranks, hybrid bitmap ==="
timeout 30s $MPIRUN -np 4 ./pdc_bfs --mode mpi1d --dir hybrid --exchange bitmap --scale 16 --roots 4 --validate

echo
echo "=== Step 5: mpi1d, 4 ranks, hybrid bitmap, 4 threads ==="
timeout 30s $MPIRUN -np 4 ./pdc_bfs --mode mpi1d --dir hybrid --exchange bitmap --threads 4 --scale 16 --roots 4 --validate
