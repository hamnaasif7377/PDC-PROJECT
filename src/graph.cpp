#include "graph.hpp"
#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <numeric>
#include <omp.h>

int block_size(int n, int p) {
    long long b = ((long long)n + p - 1) / p;
    b = ((b + 63) / 64) * 64;
    return (int)b;
}

Graph build_csr(int n, const std::vector<std::pair<int,int>>& edges) {
    Graph g; g.n = n;
    std::vector<long long> cnt(n + 1, 0);
    for (auto& e : edges) {
        if (e.first == e.second) continue;
        cnt[e.first + 1]++; cnt[e.second + 1]++;
    }
    for (int i = 0; i < n; i++) cnt[i + 1] += cnt[i];
    std::vector<int> tmp(cnt[n]);
    std::vector<long long> pos(cnt.begin(), cnt.end() - 1);
    for (auto& e : edges) {
        if (e.first == e.second) continue;
        tmp[pos[e.first]++] = e.second;
        tmp[pos[e.second]++] = e.first;
    }
    // sort + unique each list, then compact
    std::vector<long long> newlen(n, 0);
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int v = 0; v < n; v++) {
        auto b = tmp.begin() + cnt[v], e = tmp.begin() + cnt[v + 1];
        std::sort(b, e);
        newlen[v] = std::unique(b, e) - b;
    }
    g.xadj.assign(n + 1, 0);
    for (int v = 0; v < n; v++) g.xadj[v + 1] = g.xadj[v] + newlen[v];
    g.adj.resize(g.xadj[n]);
    #pragma omp parallel for schedule(static)
    for (int v = 0; v < n; v++)
        std::copy(tmp.begin() + cnt[v], tmp.begin() + cnt[v] + newlen[v], g.adj.begin() + g.xadj[v]);
    return g;
}

static inline uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static inline double u01(uint64_t& s) { return (splitmix64(s) >> 11) * (1.0 / 9007199254740992.0); }

Graph gen_kronecker(int scale, int ef, uint64_t seed) {
    const int n = 1 << scale;
    const long long m = (long long)n * ef;
    const double A = 0.57, B = 0.19, C = 0.19;
    std::vector<std::pair<int,int>> edges(m);
    const long long CH = 1 << 16;
    const long long nch = (m + CH - 1) / CH;
    #pragma omp parallel for schedule(static)
    for (long long c = 0; c < nch; c++) {      // chunked => result independent of thread count
        uint64_t s = seed * 0x100000001b3ULL + (uint64_t)c * 0x9e3779b97f4a7c15ULL;
        long long lo = c * CH, hi = std::min(m, lo + CH);
        for (long long k = lo; k < hi; k++) {
            int u = 0, v = 0;
            for (int b = 0; b < scale; b++) {
                double r = u01(s);
                int ub, vb;
                if (r < A) { ub = 0; vb = 0; }
                else if (r < A + B) { ub = 0; vb = 1; }
                else if (r < A + B + C) { ub = 1; vb = 0; }
                else { ub = 1; vb = 1; }
                u = (u << 1) | ub; v = (v << 1) | vb;
            }
            edges[k] = {u, v};
        }
    }
    // random relabelling of vertices (as Graph500 does) so hubs are not all at low ids
    std::vector<int> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    uint64_t s = seed ^ 0xabcdef12345ULL;
    for (int i = n - 1; i > 0; i--) {
        int j = (int)(splitmix64(s) % (uint64_t)(i + 1));
        std::swap(perm[i], perm[j]);
    }
    for (auto& e : edges) { e.first = perm[e.first]; e.second = perm[e.second]; }
    return build_csr(n, edges);
}

Graph load_edge_list(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open graph file " + path);
    std::vector<std::pair<int,int>> edges;
    std::string line; int mx = -1, declared = -1;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        if (line[0] == '#') {                       // optional header "# n 12" = number of vertices
            std::istringstream hs(line.substr(1)); std::string key; int val;
            if (hs >> key >> val && key == "n") declared = val;
            continue;
        }
        std::istringstream is(line); int u, v;
        if (!(is >> u >> v)) continue;
        edges.push_back({u, v}); mx = std::max(mx, std::max(u, v));
    }
    return build_csr(std::max(mx + 1, declared), edges);
}

Reordered reorder_graph(const Graph& g, const std::string& mode, int p) {
    Reordered R;
    const int n = g.n;
    if (mode == "none") {
        R.g = g; R.orig_id.resize(n); R.new_id.resize(n);
        std::iota(R.orig_id.begin(), R.orig_id.end(), 0);
        std::iota(R.new_id.begin(), R.new_id.end(), 0);
        return R;
    }
    std::vector<int> L;                       // vertices that have edges, original ids
    for (int v = 0; v < n; v++) if (g.deg(v) > 0) L.push_back(v);
    int n2 = (int)L.size();
    if (n2 == 0) throw std::runtime_error("graph has no edges");
    if (mode == "full") {
        int blk = block_size(n2, p);
        for (int b = 0; b * (long long)blk < n2; b++) {
            auto lo = L.begin() + (long long)b * blk;
            auto hi = L.begin() + std::min<long long>(n2, (long long)(b + 1) * blk);
            std::sort(lo, hi, [&](int a, int c) {
                int da = g.deg(a), dc = g.deg(c);
                return da != dc ? da > dc : a < c;
            });
        }
    } else if (mode != "zero") throw std::runtime_error("unknown reorder mode " + mode);
    R.orig_id = L;
    R.new_id.assign(n, -1);
    for (int i = 0; i < n2; i++) R.new_id[L[i]] = i;
    R.g.n = n2;
    R.g.xadj.assign(n2 + 1, 0);
    for (int i = 0; i < n2; i++) R.g.xadj[i + 1] = R.g.xadj[i] + g.deg(L[i]);
    R.g.adj.resize(R.g.xadj[n2]);
    #pragma omp parallel for schedule(dynamic, 1024)
    for (int i = 0; i < n2; i++) {
        int o = L[i]; long long w = R.g.xadj[i];
        for (long long e = g.xadj[o]; e < g.xadj[o + 1]; e++) R.g.adj[w++] = R.new_id[g.adj[e]];
        std::sort(R.g.adj.begin() + R.g.xadj[i], R.g.adj.begin() + R.g.xadj[i + 1]);
    }
    return R;
}
