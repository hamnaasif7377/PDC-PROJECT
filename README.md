# PDC Project: Partitioned BFS with MPI + OpenMP
CS-3006 Parallel and Distributed Computing, Fall 2026, Section D, Paper 16
Based on: Ueno et al., *Efficient Breadth-First Search on Massively Parallel and Distributed-Memory Machines*, Data Sci. Eng. 2:22-35, 2017.

We implement the paper's ideas at small scale (laptop, 1-4 MPI ranks, up to 8 threads).
Code was generated with Claude (AI assistant); the group runs, tests, debugs and verifies it.

## What is implemented
| Feature | Where | Paper link |
|---|---|---|
| Kronecker (Graph500) generator, CSR | `src/graph.cpp` | Sec. 6 benchmark graph |
| Sequential top-down BFS (baseline) + validator | `src/seq_bfs.cpp` | Fig. 1 |
| Sequential top-down/bottom-up hybrid baseline (`seqhybrid`) | `src/seq_bfs.cpp` `seq_hybrid_bfs` | Fig. 3 |
| 1-D MPI top-down BFS (`Alltoallv` of (v,parent) pairs, `Allreduce` termination) | `src/bfs_mpi.cpp` `bfs_1d` | Fig. 5 |
| Optimized top-down variant (`--td-variant opt`: parent pre-check, fast owner division, single-rank collectives skipped, reused buffers) | same | Fig. 5 |
| OpenMP threads per rank, CAS parents, static vs dynamic scheduling | same | Sec. 4.5 (hub load imbalance) |
| Bottom-up BFS, frontier exchange as **bitmap** or **vertex list** (visited is tracked by parent != -1) | same | Fig. 2/6, Sec. 2.2 |
| Hybrid switching (Beamer alpha/beta rule) | same | Fig. 3 |
| Vertex reordering (zero-degree removal, per-rank degree sort, original ids kept) | `src/graph.cpp` `reorder_graph` | Sec. 4.2 (simplified) |
| 2-D (R x C) partitioned top-down BFS, block-cyclic (extended feature) | `src/bfs_mpi.cpp` `bfs_2d` | Sec. 2.2, 4.4 (Yoo) |

### Honest simplifications (say these in the report / viva)
- Every rank generates and holds the full graph from the same seed and uses only its own part. This is for simplicity; it does not save memory like the paper's truly distributed graph.
- Reordering is done once at graph generation (per-rank degree sort, no inter-node reordering), not distributed with all-to-all.
- 2-D supports top-down only (no 2-D bottom-up). The bitmap-based sparse matrix, K-Computer/Tofu tuning and billion-vertex graphs are not implemented.
- Bitmaps are used for the bottom-up frontier exchange; visited vertices are represented by parent != -1.
- The hybrid rule is a simplified Beamer alpha/beta heuristic.
- GTEPS is approximate: reached-component edges divided by median time.
- The bytes metric counts application payload sent to other ranks; it excludes count messages and the final parent gather.

## Who owns what (explain your part in the viva)
- **Member 1 (Laila):** `graph.cpp` (generator, CSR, reordering), `seq_bfs.cpp` (baseline + validator), `test_validator.cpp`, `data/tiny12*`.
- **Member 2 (Hamna):** `bfs_1d` top-down + MPI exchange, `bfs_2d` / `setup_2d`, correctness runs on 1/2/4 ranks.
- **Member 3 (Maham):** OpenMP scheduling, bottom-up + bitmap vs list, hybrid switching, experiments + results.

## Build and run (Ubuntu / WSL2)
```bash
sudo apt update && sudo apt install -y build-essential openmpi-bin libopenmpi-dev
make                       # builds ./pdc_bfs
make test                  # validator negative tests + all correctness tests
mpirun --oversubscribe --bind-to none -np 4 ./pdc_bfs --mode mpi1d --dir hybrid --exchange bitmap \
       --reorder full --threads 2 --scale 18 --roots 8 --validate
mpirun --oversubscribe --bind-to none -np 4 ./pdc_bfs --mode mpi2d --grid 2x2 --scale 16 --validate
SCALE=18 ROOTS=8 REPEAT=3 bash scripts/run_experiments.sh   # writes results/results_scale18.csv
python3 scripts/analyze.py results/results_scale18.csv   # writes ..._scaling.csv, ..._algorithm.csv, ..._td_variant.csv
python3 scripts/plot.py results/results_scale18_scaling.csv
```
Options: `--mode seq|seqhybrid|mpi1d|mpi2d  --dir td|bu|hybrid  --exchange list|bitmap
--td-variant orig|opt  --reorder none|zero|full  --sched static|dynamic  --threads T  --reps R
--scale S  --roots N  --grid RxC  --validate  --csv file  --label text`.

## Correctness
`make test` checks (a) the validator rejects wrong BFS trees, (b) the hand-checked 12-vertex graph
(`data/tiny12.txt`, expected levels in `data/tiny12_levels_root0.txt`) for 1/2/4 ranks and all options,
(c) random Kronecker graphs: parents validated and levels compared with sequential BFS on the original graph,
including the sequential hybrid baseline (`--mode seqhybrid`) and the optimized top-down variant (`--td-variant opt`).

## Experiments (scripts/run_experiments.sh)
E1 baseline | E2 MPI scaling | E3 OpenMP threads and static vs dynamic | E4 list vs bitmap (bytes + time)
E5 top-down vs bottom-up vs hybrid | E6 reordering none/zero/full | E7 1-D vs 2-D
E8 top-down orig vs opt at scale 18 | E9 scale-20 scaling.
`REPEAT` controls separate runs per configuration; system information is written to `results/system_info.txt`.
Scaling speedup uses the same mode/dir/exchange/reorder/sched/td_variant at ranks=1, threads=1 as its baseline; efficiency E = S / (ranks * threads). Algorithm comparison uses top-down at the same ranks and threads. The orig-vs-opt table uses top-down orig at the same ranks and threads. Time covers the BFS kernel only: one untimed warm-up per root, then `--reps` timed runs; median, min and standard deviation are reported over all timed runs.
Run on a laptop under WSL2: MPI "communication" is a memory copy, so MPI speedup can be small or negative; report and explain it.

## References
See the proposal. Graph500 reference code and the GAP Benchmark Suite were only read to understand the algorithm; all code here is our own (AI-generated and verified by the group).
Official Graph500 repository: https://github.com/suzumura/graph500 (Apache 2.0). It is a reference only; no code was copied from it.
