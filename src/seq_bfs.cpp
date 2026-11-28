#include "seq_bfs.hpp"
#include <algorithm>
#include <cstdlib>

void seq_bfs(const Graph& g, int root, std::vector<int>& parent, std::vector<int>& level) {
    parent.assign(g.n, -1); level.assign(g.n, -1);
    std::vector<int> q; q.reserve(g.n);
    parent[root] = root; level[root] = 0; q.push_back(root);
    for (size_t h = 0; h < q.size(); h++) {
        int u = q[h];
        for (long long e = g.xadj[u]; e < g.xadj[u + 1]; e++) {
            int v = g.adj[e];
            if (parent[v] == -1) { parent[v] = u; level[v] = level[u] + 1; q.push_back(v); }
        }
    }
}

bool validate_bfs(const Graph& g, int root, const std::vector<int>& parent,
                  std::vector<int>& level, std::string& err) {
    const int n = g.n;
    if ((int)parent.size() != n) { err = "parent array has wrong size"; return false; }
    if (parent[root] != root) { err = "parent[root] != root"; return false; }
    level.assign(n, -1); level[root] = 0;
    std::vector<int> chain;
    for (int v = 0; v < n; v++) {
        if (parent[v] == -1 || level[v] != -1) continue;
        chain.clear(); int x = v;
        while (level[x] == -1) {
            chain.push_back(x);
            int p = parent[x];
            if (p < 0 || p >= n) { err = "bad parent of vertex " + std::to_string(x); return false; }
            if (parent[p] == -1) { err = "parent of " + std::to_string(x) + " is unreached"; return false; }
            if ((int)chain.size() > n) { err = "cycle in parent tree"; return false; }
            x = p;
        }
        int base = level[x];
        for (int k = (int)chain.size() - 1; k >= 0; k--) level[chain[k]] = ++base;
    }
    for (int v = 0; v < n; v++) {
        if (parent[v] == -1 || v == root) continue;
        if (!std::binary_search(g.adj.begin() + g.xadj[v], g.adj.begin() + g.xadj[v + 1], parent[v])) {
            err = "parent edge (" + std::to_string(v) + "," + std::to_string(parent[v]) + ") not in graph"; return false;
        }
    }
    for (int u = 0; u < n; u++) {
        for (long long e = g.xadj[u]; e < g.xadj[u + 1]; e++) {
            int v = g.adj[e];
            if ((level[u] >= 0) != (level[v] >= 0)) {
                err = "edge (" + std::to_string(u) + "," + std::to_string(v) + ") joins reached and unreached vertex"; return false;
            }
            if (level[u] >= 0 && std::abs(level[u] - level[v]) > 1) {
                err = "edge (" + std::to_string(u) + "," + std::to_string(v) + ") spans more than one level"; return false;
            }
        }
    }
    return true;
}
