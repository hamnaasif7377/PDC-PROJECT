// bfs_mpi.hpp : distributed BFS (MPI + OpenMP)
//  bfs_1d : 1-D vertex partition, top-down / bottom-up / hybrid, list or bitmap frontier exchange
//           OWNER: Member 2 (Hamna) = top-down + MPI exchange
//                  Member 3 (Maham) = bottom-up, hybrid switching, OpenMP scheduling, bitmaps
//  bfs_2d : 2-D (R x C) partitioned top-down     OWNER: Member 2 (Hamna)  [extended feature]
#pragma once
#include "graph.hpp"
#include <mpi.h>
#include <string>
#include <vector>

struct BfsOpts {
    std::string dir = "td";        // td | bu | hybrid
    std::string exchange = "list"; // list | bitmap   (frontier exchange format in bottom-up)
    std::string td_variant = "orig"; // orig | opt (top-down only)
    double alpha = 14.0, beta = 24.0; // Beamer switching parameters
};

struct BfsStats {
    long long bytes = 0;   // bytes this rank sent to OTHER ranks during one BFS
    int levels = 0, td_levels = 0, bu_levels = 0;
};

// Vertex v is owned by rank v/blk (blk = block_size(n,p)). parent_local[i] is parent of vertex lo+i.
void bfs_1d(const Graph& g, int root, MPI_Comm comm, const BfsOpts& o,
            std::vector<int>& parent_local, BfsStats& st);

// 2-D: process (i,j) = rank i*C+j. Each rank keeps only its block of the adjacency matrix.
struct Grid2D {
    int R = 1, C = 1, i = 0, j = 0, blk = 0;
    MPI_Comm world = MPI_COMM_WORLD, rowc = MPI_COMM_NULL, colc = MPI_COMM_NULL;
    std::vector<long long> xadj;   // local CSR, rows = u in this column block
    std::vector<int> adj;
};
void setup_2d(const Graph& g, MPI_Comm comm, int R, int C, Grid2D& G);
void bfs_2d(const Graph& g, int root, Grid2D& G, std::vector<int>& parent_local, BfsStats& st);
void free_2d(Grid2D& G);
