#include "bfs_mpi.hpp"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <omp.h>
#include <stdexcept>

static inline bool cas_parent(int* a, int val) {
    int expect = -1;
    return __atomic_compare_exchange_n(a, &expect, val, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
}
static inline bool test_bit(const uint64_t* b, int i) { return (b[i >> 6] >> (i & 63)) & 1ULL; }
static inline void set_bit(uint64_t* b, int i) { b[i >> 6] |= 1ULL << (i & 63); }

// -------- helpers: exchange (v,u) pairs with Alltoallv --------------------------------------
// send[d] holds pairs (v,u) flattened. Returns received flat array; adds off-rank bytes to st.
static void exchange_pairs(const std::vector<std::vector<int>>& send, MPI_Comm comm, int me,
                           std::vector<int>& recv, BfsStats& st) {
    int p; MPI_Comm_size(comm, &p);
    std::vector<int> sc(p), sd(p + 1, 0), rc(p), rd(p + 1, 0);
    for (int d = 0; d < p; d++) { sc[d] = (int)send[d].size(); sd[d + 1] = sd[d] + sc[d]; }
    std::vector<int> sbuf(sd[p]);
    for (int d = 0; d < p; d++) std::copy(send[d].begin(), send[d].end(), sbuf.begin() + sd[d]);
    MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, comm);
    for (int d = 0; d < p; d++) rd[d + 1] = rd[d] + rc[d];
    recv.resize(rd[p]);
    MPI_Alltoallv(sbuf.data(), sc.data(), sd.data(), MPI_INT, recv.data(), rc.data(), rd.data(), MPI_INT, comm);
    for (int d = 0; d < p; d++) if (d != me) st.bytes += (long long)sc[d] * 4;
}

// ====================================== 1-D BFS ===============================================
void bfs_1d(const Graph& g, int root, MPI_Comm comm, const BfsOpts& o,
            std::vector<int>& parent_local, BfsStats& st) {
    int p, me; MPI_Comm_size(comm, &p); MPI_Comm_rank(comm, &me);
    const int n = g.n, blk = block_size(n, p);
    const int lo = std::min<long long>(n, (long long)me * blk);
    const int hi = std::min<long long>(n, (long long)(me + 1) * blk);
    const int nloc = hi - lo, W = blk / 64;
    const int T = omp_get_max_threads();
    st = BfsStats();
    parent_local.assign(nloc, -1);
    std::vector<int> front, next;
    if (root >= lo && root < hi) { parent_local[root - lo] = root; front.push_back(root); }
    long long nf_global = 1;
    const long long total_deg = g.directed_edges();
    long long visited_deg = 0;
    bool bu_mode = (o.dir == "bu");
    std::vector<uint64_t> seg(W), gb((size_t)W * p);

    while (nf_global > 0) {
        // ---- direction choice (Beamer heuristic for hybrid) ----
        if (o.dir == "hybrid") {
            long long mf_loc = 0;
            for (int u : front) mf_loc += g.deg(u);
            long long mf = 0;
            MPI_Allreduce(&mf_loc, &mf, 1, MPI_LONG_LONG, MPI_SUM, comm);
            visited_deg += mf;
            long long mu = total_deg - visited_deg;
            if (!bu_mode && mf > mu / o.alpha) bu_mode = true;
            else if (bu_mode && nf_global < (long long)(n / o.beta)) bu_mode = false;
        }
        next.clear();
        std::vector<std::vector<int>> tnext(T);

        if (!bu_mode) {
            // ------------------------ TOP-DOWN level --------------------------------------------
            std::vector<std::vector<std::vector<int>>> tsend(T, std::vector<std::vector<int>>(p));
            #pragma omp parallel
            {
                int t = omp_get_thread_num();
                auto& sb = tsend[t]; auto& nx = tnext[t];
                #pragma omp for schedule(runtime)
                for (size_t i = 0; i < front.size(); i++) {
                    int u = front[i];
                    for (long long e = g.xadj[u]; e < g.xadj[u + 1]; e++) {
                        int v = g.adj[e], d = v / blk;
                        if (d == me) { if (cas_parent(&parent_local[v - lo], u)) nx.push_back(v); }
                        else { sb[d].push_back(v); sb[d].push_back(u); }
                    }
                }
            }
            std::vector<std::vector<int>> send(p);
            for (int d = 0; d < p; d++) for (int t = 0; t < T; t++)
                send[d].insert(send[d].end(), tsend[t][d].begin(), tsend[t][d].end());
            std::vector<int> recv;
            exchange_pairs(send, comm, me, recv, st);
            #pragma omp parallel
            {
                auto& nx = tnext[omp_get_thread_num()];
                #pragma omp for schedule(runtime)
                for (long long k = 0; k < (long long)recv.size() / 2; k++) {
                    int v = recv[2 * k], u = recv[2 * k + 1];
                    if (cas_parent(&parent_local[v - lo], u)) nx.push_back(v);
                }
            }
            st.td_levels++;
        } else {
            // ------------------------ BOTTOM-UP level -------------------------------------------
            // 1) every rank needs the whole frontier as a bitmap
            if (o.exchange == "bitmap") {
                std::fill(seg.begin(), seg.end(), 0);
                for (int u : front) set_bit(seg.data(), u - lo);
                MPI_Allgather(seg.data(), W, MPI_UINT64_T, gb.data(), W, MPI_UINT64_T, comm);
                st.bytes += (long long)W * 8 * (p - 1);
            } else {                                   // plain vertex list
                std::vector<int> cnt(p), dsp(p + 1, 0);
                int mine = (int)front.size();
                MPI_Allgather(&mine, 1, MPI_INT, cnt.data(), 1, MPI_INT, comm);
                for (int d = 0; d < p; d++) dsp[d + 1] = dsp[d] + cnt[d];
                std::vector<int> all(dsp[p]);
                MPI_Allgatherv(front.data(), mine, MPI_INT, all.data(), cnt.data(), dsp.data(), MPI_INT, comm);
                st.bytes += (long long)mine * 4 * (p - 1);
                std::fill(gb.begin(), gb.end(), 0);
                for (int u : all) set_bit(gb.data(), u);
            }
            // 2) each unvisited local vertex looks for a parent in the frontier (no CAS needed)
            #pragma omp parallel
            {
                auto& nx = tnext[omp_get_thread_num()];
                #pragma omp for schedule(runtime)
                for (int i = 0; i < nloc; i++) {
                    if (parent_local[i] != -1) continue;
                    int v = lo + i;
                    for (long long e = g.xadj[v]; e < g.xadj[v + 1]; e++) {
                        int u = g.adj[e];
                        if (test_bit(gb.data(), u)) { parent_local[i] = u; nx.push_back(v); break; }
                    }
                }
            }
            st.bu_levels++;
        }
        for (int t = 0; t < T; t++) next.insert(next.end(), tnext[t].begin(), tnext[t].end());
        front.swap(next);
        long long nl = (long long)front.size();
        MPI_Allreduce(&nl, &nf_global, 1, MPI_LONG_LONG, MPI_SUM, comm);
        st.levels++;
    }
}

// ====================================== 2-D BFS ===============================================
// Piece k = vertices [k*blk,(k+1)*blk) is owned by rank k = i*C+j.
//  edge (u,v) is stored on process (row = piece(v)/C , col = piece(u)%C)  (block-cyclic, Yoo)
//  => owners of u in column-block j are exactly the processes of column j (column Allgatherv)
//  => owners of v in row-block i are exactly the processes of row i      (row Alltoallv)
static inline int u_index(int u, int blk, int C) {
    int k = u / blk, m = k / C;
    return m * blk + (u - k * blk);
}

void setup_2d(const Graph& g, MPI_Comm comm, int R, int C, Grid2D& G) {
    int p, me; MPI_Comm_size(comm, &p); MPI_Comm_rank(comm, &me);
    if (R * C != p) throw std::runtime_error("grid R*C must equal number of ranks");
    G.R = R; G.C = C; G.world = comm; G.i = me / C; G.j = me % C; G.blk = block_size(g.n, p);
    MPI_Comm_split(comm, G.i, G.j, &G.rowc);   // same row  -> rank in rowc = j
    MPI_Comm_split(comm, G.j, G.i, &G.colc);   // same col  -> rank in colc = i
    const int blk = G.blk, rows = R * blk;
    G.xadj.assign(rows + 1, 0);
    for (int u = 0; u < g.n; u++) {
        if ((u / blk) % C != G.j) continue;
        int idx = u_index(u, blk, C), c = 0;
        for (long long e = g.xadj[u]; e < g.xadj[u + 1]; e++) if (g.adj[e] / blk / C == G.i) c++;
        G.xadj[idx + 1] = c;
    }
    for (int r = 0; r < rows; r++) G.xadj[r + 1] += G.xadj[r];
    G.adj.resize(G.xadj[rows]);
    for (int u = 0; u < g.n; u++) {
        if ((u / blk) % C != G.j) continue;
        long long w = G.xadj[u_index(u, blk, C)];
        for (long long e = g.xadj[u]; e < g.xadj[u + 1]; e++) if (g.adj[e] / blk / C == G.i) G.adj[w++] = g.adj[e];
    }
}
void free_2d(Grid2D& G) {
    if (G.rowc != MPI_COMM_NULL) MPI_Comm_free(&G.rowc);
    if (G.colc != MPI_COMM_NULL) MPI_Comm_free(&G.colc);
}

void bfs_2d(const Graph& g, int root, Grid2D& G, std::vector<int>& parent_local, BfsStats& st) {
    int p, me; MPI_Comm_size(G.world, &p); MPI_Comm_rank(G.world, &me);
    const int n = g.n, blk = G.blk, C = G.C, T = omp_get_max_threads();
    const int lo = std::min<long long>(n, (long long)me * blk);
    const int hi = std::min<long long>(n, (long long)(me + 1) * blk);
    st = BfsStats();
    parent_local.assign(hi - lo, -1);
    std::vector<int> front, next;
    if (root >= lo && root < hi) { parent_local[root - lo] = root; front.push_back(root); }
    long long nf_global = 1;
    while (nf_global > 0) {
        // 1) gather the frontier of my column block (Allgatherv inside the column)
        int R = G.R, mine = (int)front.size();
        std::vector<int> cnt(R), dsp(R + 1, 0);
        MPI_Allgather(&mine, 1, MPI_INT, cnt.data(), 1, MPI_INT, G.colc);
        for (int d = 0; d < R; d++) dsp[d + 1] = dsp[d] + cnt[d];
        std::vector<int> gf(dsp[R]);
        MPI_Allgatherv(front.data(), mine, MPI_INT, gf.data(), cnt.data(), dsp.data(), MPI_INT, G.colc);
        st.bytes += (long long)mine * 4 * (R - 1);
        // 2) expand with my block of the matrix; destination = column of the owner of v
        std::vector<std::vector<int>> tnext_dummy;
        std::vector<std::vector<int>> tnext(T);
        std::vector<std::vector<std::vector<int>>> tsend(T, std::vector<std::vector<int>>(C));
        #pragma omp parallel
        {
            int t = omp_get_thread_num();
            auto& sb = tsend[t]; auto& nx = tnext[t];
            #pragma omp for schedule(runtime)
            for (size_t i = 0; i < gf.size(); i++) {
                int u = gf[i], idx = u_index(u, blk, C);
                for (long long e = G.xadj[idx]; e < G.xadj[idx + 1]; e++) {
                    int v = G.adj[e], dc = (v / blk) % C;
                    if (dc == G.j) { if (cas_parent(&parent_local[v - lo], u)) nx.push_back(v); }
                    else { sb[dc].push_back(v); sb[dc].push_back(u); }
                }
            }
        }
        std::vector<std::vector<int>> send(C);
        for (int d = 0; d < C; d++) for (int t = 0; t < T; t++)
            send[d].insert(send[d].end(), tsend[t][d].begin(), tsend[t][d].end());
        // 3) exchange along the row
        std::vector<int> recv;
        exchange_pairs(send, G.rowc, G.j, recv, st);
        #pragma omp parallel
        {
            auto& nx = tnext[omp_get_thread_num()];
            #pragma omp for schedule(runtime)
            for (long long k = 0; k < (long long)recv.size() / 2; k++) {
                int v = recv[2 * k], u = recv[2 * k + 1];
                if (cas_parent(&parent_local[v - lo], u)) nx.push_back(v);
            }
        }
        next.clear();
        for (int t = 0; t < T; t++) next.insert(next.end(), tnext[t].begin(), tnext[t].end());
        front.swap(next);
        long long nl = (long long)front.size();
        MPI_Allreduce(&nl, &nf_global, 1, MPI_LONG_LONG, MPI_SUM, G.world);
        st.levels++; st.td_levels++;
    }
}
