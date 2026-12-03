// main.cpp : driver. Generates/loads graph, applies reordering, runs BFS on several roots,
// validates against the sequential BFS, writes timing results (CSV).
#include "bfs_mpi.hpp"
#include "graph.hpp"
#include "seq_bfs.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <omp.h>

struct Args {
    std::string mode = "mpi1d", dir = "td", exchange = "list", reorder = "none", sched = "static";
    std::string td_variant = "orig", graph, csv, label;
    int scale = 12, ef = 16, roots = 4, threads = 1, R = 0, C = 0, root = -1, reps = 3;
    bool validate = false, print_levels = false;
    uint64_t seed = 1;
};

static void usage() {
    puts("usage: pdc_bfs [--mode seq|seqhybrid|mpi1d|mpi2d] [--dir td|bu|hybrid] [--exchange list|bitmap]\n"
         "               [--td-variant orig|opt] [--reorder none|zero|full] [--scale S] [--ef 16]\n"
         "               [--roots N] [--root V] [--threads T] [--reps R] [--sched static|dynamic]\n"
         "               [--grid RxC] [--graph file] [--validate] [--print-levels] [--csv out.csv]\n"
         "               [--label text] [--seed K]");
}

static Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; i++) {
        std::string k = argv[i];
        auto val = [&]() -> std::string { if (i + 1 >= argc) { usage(); exit(2); } return argv[++i]; };
        if (k == "--mode") a.mode = val();
        else if (k == "--dir") a.dir = val();
        else if (k == "--exchange") a.exchange = val();
        else if (k == "--td-variant") a.td_variant = val();
        else if (k == "--reorder") a.reorder = val();
        else if (k == "--sched") a.sched = val();
        else if (k == "--graph") a.graph = val();
        else if (k == "--csv") a.csv = val();
        else if (k == "--label") a.label = val();
        else if (k == "--scale") a.scale = atoi(val().c_str());
        else if (k == "--ef") a.ef = atoi(val().c_str());
        else if (k == "--roots") a.roots = atoi(val().c_str());
        else if (k == "--root") a.root = atoi(val().c_str());
        else if (k == "--threads") a.threads = atoi(val().c_str());
        else if (k == "--reps") a.reps = atoi(val().c_str());
        else if (k == "--seed") a.seed = strtoull(val().c_str(), 0, 10);
        else if (k == "--grid") { std::string s = val(); sscanf(s.c_str(), "%dx%d", &a.R, &a.C); }
        else if (k == "--validate") a.validate = true;
        else if (k == "--print-levels") { a.print_levels = true; a.validate = true; }
        else { usage(); exit(2); }
    }
    return a;
}

static void summarize(const std::vector<double>& v, double& med, double& mn, double& sd) {
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    const size_t n = s.size();
    med = (n % 2) ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2]);
    mn = s.front();
    double mean = 0.0;
    for (double x : s) mean += x;
    mean /= (double)n;
    double var = 0.0;
    for (double x : s) var += (x - mean) * (x - mean);
    sd = std::sqrt(var / (double)n);
}

int main(int argc, char** argv) {
    int prov; MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &prov);
    int me, p; MPI_Comm_rank(MPI_COMM_WORLD, &me); MPI_Comm_size(MPI_COMM_WORLD, &p);
    Args a = parse(argc, argv);
    if (me == 0 && prov < MPI_THREAD_FUNNELED)
        fprintf(stderr, "warning: MPI thread level %d is below MPI_THREAD_FUNNELED (%d)\n", prov, (int)MPI_THREAD_FUNNELED);
    const bool valid_mode = a.mode == "seq" || a.mode == "seqhybrid" ||
                            a.mode == "mpi1d" || a.mode == "mpi2d";
    const bool valid_dir = a.dir == "td" || a.dir == "bu" || a.dir == "hybrid";
    const bool valid_exchange = a.exchange == "list" || a.exchange == "bitmap";
    const bool valid_sched = a.sched == "static" || a.sched == "dynamic";
    const bool valid_td_variant = a.td_variant == "orig" || a.td_variant == "opt";
    if (!valid_mode || !valid_dir || !valid_exchange || !valid_sched || !valid_td_variant || a.reps < 1) {
        if (me == 0) usage();
        MPI_Finalize();
        return 2;
    }
    omp_set_num_threads(a.threads);
    omp_set_schedule(a.sched == "dynamic" ? omp_sched_dynamic : omp_sched_static, a.sched == "dynamic" ? 64 : 0);
    const bool seqlike = (a.mode == "seq" || a.mode == "seqhybrid");
    if (seqlike && p != 1) { if (me == 0) puts("mode seq/seqhybrid needs exactly 1 rank"); MPI_Finalize(); return 2; }
    if (a.mode == "mpi2d") {
        if (a.R == 0) { a.R = 1; a.C = p; }
        if (a.R * a.C != p) { if (me == 0) puts("grid RxC must equal number of ranks"); MPI_Finalize(); return 2; }
        if (a.dir != "td") { if (me == 0) puts("2-D mode supports --dir td only"); MPI_Finalize(); return 2; }
    }

    // ---- graph (identical on every rank) ----
    double t0 = MPI_Wtime();
    Graph g0 = a.graph.empty() ? gen_kronecker(a.scale, a.ef, a.seed) : load_edge_list(a.graph);
    Reordered R = reorder_graph(g0, a.reorder, seqlike ? 1 : p);
    const Graph& g = R.g;
    double t_graph = MPI_Wtime() - t0;
    if (me == 0)
        printf("graph: %d vertices (%d after reorder '%s'), %lld undirected edges, build %.2fs | ranks=%d threads=%d mode=%s dir=%s exch=%s sched=%s\n",
               g0.n, g.n, a.reorder.c_str(), g.directed_edges() / 2, t_graph, p, a.threads, a.mode.c_str(),
               a.dir.c_str(), a.exchange.c_str(), a.sched.c_str());

    // ---- roots (original ids, degree>0), deterministic ----
    std::vector<int> roots;
    if (a.root >= 0) {
        if (a.root >= g0.n) {
            if (me == 0) printf("--root %d is out of range [0,%d)\n", a.root, g0.n);
            MPI_Finalize();
            return 2;
        }
        roots.push_back(a.root);
    } else {
        std::vector<int> pool;
        pool.reserve(g0.n);
        for (int v = 0; v < g0.n; v++) if (g0.deg(v) > 0) pool.push_back(v);
        int want = std::min(a.roots, (int)pool.size());
        if (want < 0) want = 0;
        uint64_t s = a.seed * 7919 + 13;
        for (int i = 0; i < want; i++) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            size_t j = (size_t)i + (size_t)((s >> 33) % (uint64_t)(pool.size() - i));
            std::swap(pool[i], pool[j]);
            roots.push_back(pool[i]);
        }
    }

    BfsOpts o; o.dir = a.dir; o.exchange = a.exchange; o.td_variant = a.td_variant;
    Grid2D G2;
    if (a.mode == "mpi2d") setup_2d(g, MPI_COMM_WORLD, a.R, a.C, G2);

    std::vector<double> times; double bytes_sum = 0; long long lv = 0, tdl = 0, bul = 0; double edges_sum = 0;
    int roots_done = 0;
    bool all_ok = true;
    const int blk = block_size(g.n, p);
    std::vector<int> parent_local, parent_g, level_g, pseq, lseq0, ref_levels;
    std::vector<int> counts(p), displs(p + 1, 0);
    for (int r = 0; r < p; r++) {
        int lo = (int)std::min<long long>(g.n, (long long)r * blk), hi = (int)std::min<long long>(g.n, (long long)(r + 1) * blk);
        counts[r] = hi - lo; displs[r + 1] = displs[r] + counts[r];
    }

    for (size_t ri = 0; ri < roots.size(); ri++) {
        int root0 = roots[ri], root = R.new_id[root0];
        if (root < 0) { if (me == 0) printf("root %d has no edges\n", root0); continue; }
        auto run_bfs = [&](BfsStats& s) {
            if (a.mode == "seq") seq_bfs(g, root, parent_g, level_g);
            else if (a.mode == "seqhybrid")
                seq_hybrid_bfs(g, root, parent_g, level_g, o.alpha, o.beta,
                               &s.levels, &s.td_levels, &s.bu_levels);
            else if (a.mode == "mpi1d") bfs_1d(g, root, MPI_COMM_WORLD, o, parent_local, s);
            else bfs_2d(g, root, G2, parent_local, s);
        };
        BfsStats warm_st;
        run_bfs(warm_st);

        BfsStats st;
        std::vector<double> root_times;
        for (int rep = 0; rep < a.reps; rep++) {
            MPI_Barrier(MPI_COMM_WORLD);
            double ts = MPI_Wtime();
            run_bfs(st);
            MPI_Barrier(MPI_COMM_WORLD);
            double te = MPI_Wtime() - ts;
            root_times.push_back(te);
            times.push_back(te);
        }
        double rmed, rmin, rsd;
        summarize(root_times, rmed, rmin, rsd);
        roots_done++;

        // ---- gather parents (not timed) ----
        if (!seqlike) {
            if (me == 0) parent_g.assign(g.n, -1);
            MPI_Gatherv(parent_local.data(), (int)parent_local.size(), MPI_INT, parent_g.data(), counts.data(), displs.data(), MPI_INT, 0, MPI_COMM_WORLD);
        }
        double bytes = (double)st.bytes, bsum = 0;
        MPI_Reduce(&bytes, &bsum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
        bytes_sum += bsum; lv += st.levels; tdl += st.td_levels; bul += st.bu_levels;
        if (me == 0) {
            long long ed = 0;
            for (int v = 0; v < g.n; v++) if (parent_g[v] != -1) ed += g.deg(v);
            edges_sum += ed / 2.0;
            if (a.validate) {
                std::string err; bool ok = validate_bfs(g, root, parent_g, level_g, err);
                if (ok) {   // cross-check levels against sequential BFS on the ORIGINAL graph
                    seq_bfs(g0, root0, pseq, lseq0);
                    for (int v = 0; v < g0.n && ok; v++) {
                        int nv = R.new_id[v], lvl = nv < 0 ? -1 : level_g[nv];
                        if (lvl != lseq0[v]) { ok = false; err = "level mismatch at original vertex " + std::to_string(v); }
                    }
                }
                if (!ok) { printf("root %d: FAIL (%s)\n", root0, err.c_str()); all_ok = false; }
                else printf("root %d: ok  median %.2f ms  min %.2f ms  sd %.3f ms  levels %d  bytes_sent %.0f\n", root0, rmed * 1e3, rmin * 1e3, rsd * 1e3, st.levels, bsum);
                if (a.print_levels && ok) {
                    printf("LEVELS:");
                    for (int v = 0; v < g0.n; v++) { int nv = R.new_id[v]; printf(" %d", nv < 0 ? -1 : level_g[nv]); }
                    printf("\n");
                }
            } else printf("root %d: median %.2f ms  min %.2f ms  sd %.3f ms  levels %d  bytes_sent %.0f\n", root0, rmed * 1e3, rmin * 1e3, rsd * 1e3, st.levels, bsum);
        }
    }
    int ok_i = all_ok ? 1 : 0; MPI_Bcast(&ok_i, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (me == 0 && !times.empty()) {
        double med, mn, sd;
        summarize(times, med, mn, sd);
        double gteps = (edges_sum / (double)roots_done) / med / 1e9;
        double nr = (double)roots_done;
        printf("SUMMARY median %.3f ms  min %.3f ms  sd %.3f ms  GTEPS %.4f  bytes/BFS %.0f  valid=%s\n", med * 1e3, mn * 1e3, sd * 1e3, gteps, bytes_sum / nr, a.validate ? (ok_i ? "yes" : "NO") : "not-checked");
        if (!a.csv.empty()) {
            bool fresh = !std::ifstream(a.csv).good();
            std::ofstream f(a.csv, std::ios::app);
            if (fresh) f << "label,mode,dir,exchange,reorder,sched,td_variant,scale,vertices,ranks,threads,grid,roots,median_ms,min_ms,gteps,bytes_per_bfs,levels,td_levels,bu_levels,valid\n";
            f << a.label << ',' << a.mode << ',' << a.dir << ',' << a.exchange << ',' << a.reorder << ',' << a.sched << ',' << a.td_variant << ',' << a.scale << ',' << g.n << ','
              << p << ',' << a.threads << ',' << (a.mode == "mpi2d" ? std::to_string(a.R) + "x" + std::to_string(a.C) : "-") << ',' << roots_done << ','
              << med * 1e3 << ',' << mn * 1e3 << ',' << gteps << ',' << bytes_sum / nr << ',' << lv / nr << ',' << tdl / nr << ',' << bul / nr << ','
              << (a.validate ? (ok_i ? "yes" : "NO") : "not-checked") << '\n';
        }
    }
    if (a.mode == "mpi2d") free_2d(G2);
    MPI_Finalize();
    return ok_i ? 0 : 1;
}
