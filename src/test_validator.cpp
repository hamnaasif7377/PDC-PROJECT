// Negative test: the validator must REJECT corrupted BFS trees. (OWNER: Member 1)
#include "graph.hpp"
#include "seq_bfs.hpp"
#include <cstdio>
int main() {
    Graph g = load_edge_list("data/tiny12.txt");
    std::vector<int> par, lvl, l2; std::string err; int bad = 0, total = 0;
    seq_bfs(g, 0, par, lvl);
    auto expect = [&](const char* what, bool accepted, bool should) {
        total++; if (accepted != should) { bad++; printf("WRONG: %s\n", what); } else printf("ok: %s\n", what);
    };
    expect("correct tree accepted", validate_bfs(g, 0, par, l2, err), true);
    auto p = par; p[0] = 1;            expect("root not its own parent rejected", validate_bfs(g, 0, p, l2, err), false);
    p = par; p[10] = 0;                expect("parent edge that does not exist rejected", validate_bfs(g, 0, p, l2, err), false);
    p = par; p[7] = 9; p[9] = 7;       expect("cycle rejected", validate_bfs(g, 0, p, l2, err), false);
    p = par; p[10] = -1;               expect("missed vertex (reached neighbour, unreached child) rejected", validate_bfs(g, 0, p, l2, err), false);
    p = par; p[7] = 4; p[4] = 2; p[2] = 5; p[5] = 7; expect("another cycle rejected", validate_bfs(g, 0, p, l2, err), false);
    p = par; p[9] = 8; p[8] = 6;       // valid alternative parents (still a legal BFS tree)
    expect("different but valid tree accepted", validate_bfs(g, 0, p, l2, err), true);
    printf("%d/%d validator checks behaved correctly\n", total - bad, total);
    return bad ? 1 : 0;
}
