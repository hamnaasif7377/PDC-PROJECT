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
static inline bool cas_parent_opt(int* a, int val) {
    if (__atomic_load_n(a, __ATOMIC_RELAXED) != -1) return false;
    return cas_parent(a, val);
}
struct FastDiv {
    uint32_t d = 1;
    uint64_t m = 0;
    int shift = 0;
    bool pow2 = true;
    void init(uint32_t divisor) {
        d = divisor;
        pow2 = (d & (d - 1)) == 0;
        shift = 0;
        if (pow2) {
            while ((1ULL << shift) < (uint64_t)d) shift++;
        } else {
            m = (uint64_t)((((__uint128_t)1 << 64) / d) + 1);
        }
    }
    inline int operator()(uint32_t x) const {
        if (pow2) return (int)(x >> shift);
        uint32_t q = (uint32_t)(((__uint128_t)x * m) >> 64);
        if ((uint64_t)q * d > x) q--;
        else if ((uint64_t)(q + 1) * d <= x) q++;
        return (int)q;
    }
};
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

static void exchange_pairs_reuse(const std::vector<std::vector<int>>& send, MPI_Comm comm, int me,
                                 std::vector<int>& recv, std::vector<int>& sc, std::vector<int>& sd,
                                 std::vector<int>& rc, std::vector<int>& rd, std::vector<int>& sbuf,
                                 BfsStats& st) {
    int p; MPI_Comm_size(comm, &p);
    sc.resize(p); sd.resize(p + 1); rc.resize(p); rd.resize(p + 1);
    sd[0] = 0;
    for (int d = 0; d < p; d++) { sc[d] = (int)send[d].size(); sd[d + 1] = sd[d] + sc[d]; }
    sbuf.resize(sd[p]);
    for (int d = 0; d < p; d++) std::copy(send[d].begin(), send[d].end(), sbuf.begin() + sd[d]);
    MPI_Alltoall(sc.data(), 1, MPI_INT, rc.data(), 1, MPI_INT, comm);
    rd[0] = 0;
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
    const bool opt_td = (o.td_variant == "opt");
    FastDiv fast_blk;
    if (opt_td) fast_blk.init((uint32_t)blk);
    std::vector<std::vector<int>> opt_tnext;
    std::vector<std::vector<std::vector<int>>> opt_tsend;
    std::vector<std::vector<int>> opt_send;
    std::vector<int> opt_recv, opt_sc, opt_sd, opt_rc, opt_rd, opt_sbuf;
    if (opt_td) {
        opt_tnext.resize(T);
        if (p > 1) {
            opt_tsend.assign(T, std::vector<std::vector<int>>(p));
            opt_send.resize(p);
            opt_sc.resize(p); opt_sd.resize(p + 1);
            opt_rc.resize(p); opt_rd.resize(p + 1);
        }
    }

    while (nf_global > 0) {
        // ---- direction choice (Beamer heuristic for hybrid) ----
        if (o.dir == "hybrid") {
            long long mf_loc = 0;
            for (int u : front) mf_loc += g.deg(u);
            long long mf = mf_loc;
            if (!opt_td || p > 1) MPI_Allreduce(&mf_loc, &mf, 1, MPI_LONG_LONG, MPI_SUM, comm);
            visited_deg += mf;
            long long mu = total_deg - visited_deg;
            if (!bu_mode && mf > mu / o.alpha) bu_mode = true;
            else if (bu_mode && nf_global < (long long)(n / o.beta)) bu_mode = false;
        }
        next.clear();
        std::vector<std::vector<int>> tnext;
        if (!opt_td || bu_mode) tnext.resize(T);

        if (!bu_mode) {
            // ------------------------ TOP-DOWN level --------------------------------------------
            if (!opt_td) {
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
            } else {
                for (auto& v : opt_tnext) v.clear();
                if (p == 1) {
                    opt_recv.clear();
                    #pragma omp parallel
                    {
                        auto& nx = opt_tnext[omp_get_thread_num()];
                        #pragma omp for schedule(runtime)
                        for (size_t i = 0; i < front.size(); i++) {
                            int u = front[i];
                            for (long long e = g.xadj[u]; e < g.xadj[u + 1]; e++) {
                                int v = g.adj[e];
                                if (v >= lo && v < hi) {
                                    if (cas_parent_opt(&parent_local[v - lo], u)) nx.push_back(v);
                                }
                            }
                        }
                    }
                } else {
                    for (auto& tv : opt_tsend) for (auto& dv : tv) dv.clear();
                    #pragma omp parallel
                    {
                        int t = omp_get_thread_num();
                        auto& sb = opt_tsend[t]; auto& nx = opt_tnext[t];
                        #pragma omp for schedule(runtime)
                        for (size_t i = 0; i < front.size(); i++) {
                            int u = front[i];
                            for (long long e = g.xadj[u]; e < g.xadj[u + 1]; e++) {
                                int v = g.adj[e];
                                if (v >= lo && v < hi) {
                                    if (cas_parent_opt(&parent_local[v - lo], u)) nx.push_back(v);
                                } else {
                                    int d = fast_blk((uint32_t)v);
                                    sb[d].push_back(v); sb[d].push_back(u);
                                }
                            }
                        }
                    }
                    for (int d = 0; d < p; d++) {
                        auto& out = opt_send[d];
                        out.clear();
                        for (int t = 0; t < T; t++)
                            out.insert(out.end(), opt_tsend[t][d].begin(), opt_tsend[t][d].end());
                    }
                    exchange_pairs_reuse(opt_send, comm, me, opt_recv, opt_sc, opt_sd,
                                         opt_rc, opt_rd, opt_sbuf, st);
                    #pragma omp parallel
                    {
                        auto& nx = opt_tnext[omp_get_thread_num()];
                        #pragma omp for schedule(runtime)
                        for (long long k = 0; k < (long long)opt_recv.size() / 2; k++) {
                            int v = opt_recv[2 * k], u = opt_recv[2 * k + 1];
                            if (cas_parent_opt(&parent_local[v - lo], u)) nx.push_back(v);
                        }
                    }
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
        if (opt_td && !bu_mode) {
            for (int t = 0; t < T; t++) next.insert(next.end(), opt_tnext[t].begin(), opt_tnext[t].end());
        } else {
            for (int t = 0; t < T; t++) next.insert(next.end(), tnext[t].begin(), tnext[t].end());
        }
        front.swap(next);
        long long nl = (long long)front.size();
        if (opt_td && p == 1) nf_global = nl;
        else MPI_Allreduce(&nl, &nf_global, 1, MPI_LONG_LONG, MPI_SUM, comm);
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
