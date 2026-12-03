// seq_bfs.hpp : sequential baseline BFS + Graph500-style validator
// OWNER: Member 1 (Laila)
#pragma once
#include "graph.hpp"
#include <string>
#include <vector>

// Plain queue-based top-down BFS. parent[root]=root, unreached = -1, level unreached = -1
void seq_bfs(const Graph& g, int root, std::vector<int>& parent, std::vector<int>& level);

// Sequential top-down/bottom-up hybrid using the same alpha/beta switching rule as bfs_1d.
void seq_hybrid_bfs(const Graph& g, int root, std::vector<int>& parent, std::vector<int>& level,
                    double alpha = 14.0, double beta = 24.0,
                    int* levels = nullptr, int* td_levels = nullptr, int* bu_levels = nullptr);

// Validates a BFS tree (parent array, global ids). On success fills level[] derived from the tree.
// Checks: root, tree has no cycles, every parent edge exists, levels differ by <=1 across
// every edge, and no reached vertex has an unreached neighbour (whole component reached).
bool validate_bfs(const Graph& g, int root, const std::vector<int>& parent,
                  std::vector<int>& level, std::string& err);
