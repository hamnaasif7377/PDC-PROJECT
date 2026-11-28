// graph.hpp : graph data structure, generator, loader, vertex reordering
// OWNER: Member 1 (Laila)  -- generator, CSR, vertex reordering
#pragma once
#include <string>
#include <vector>
#include <cstdint>

struct Graph {
    int n = 0;                       // number of vertices
    std::vector<long long> xadj;     // CSR row starts (size n+1)
    std::vector<int> adj;            // CSR neighbours, each list sorted, no duplicates
    int deg(int v) const { return (int)(xadj[v + 1] - xadj[v]); }
    long long directed_edges() const { return (long long)adj.size(); }
};

// Vertex ownership block size used by ALL MPI code (multiple of 64 so bitmaps align)
int block_size(int n, int p);

// Build an undirected CSR graph (self loops and duplicates removed)
Graph build_csr(int n, const std::vector<std::pair<int,int>>& edges);

// Kronecker (R-MAT) graph with Graph500 parameters A=.57 B=.19 C=.19 D=.05
// Deterministic: same (scale, ef, seed) gives the same graph on every rank.
Graph gen_kronecker(int scale, int edgefactor, uint64_t seed);

// Read "u v" per line. Comment lines start with #; an optional header "# n 12" declares the
// number of vertices (needed when the last vertices have no edges)
Graph load_edge_list(const std::string& path);

// Vertex reordering. mode: "none" | "zero" | "full"
//  zero : drop vertices with no edges
//  full : drop zero-degree vertices AND sort by degree (descending) inside each
//         rank's block (per-node sorting like the paper, no inter-node reordering)
struct Reordered {
    Graph g;
    std::vector<int> orig_id;  // new id -> original id
    std::vector<int> new_id;   // original id -> new id (-1 if removed)
};
Reordered reorder_graph(const Graph& g, const std::string& mode, int p);
