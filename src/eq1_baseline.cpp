// Their final method, Eq. (8) of Birsak et al. (the paper's baseline), on the same error
// core as our algorithms (core.h). Written 2026-11-27 so that the time comparison measures
// the search only: our algorithms evaluate each error change with core.h's popcount per
// 8x8 block, while birsak.cpp walks every 4096 px pixel of the string, about 13 times
// slower per check. The algorithm is birsak.cpp's GreedyBinary::run unchanged:
//   repeat (at most 30 rounds):
//     addition: score every string that is off, then add strings best first with a lazy
//       priority queue (stored gains are plain gains: a gain can rise in a block the string
//       would over-darken, Proposition 1 of the paper, so a lazy pick is not always a best
//       string; theory/lazy_audit.cpp measures how often);
//     removal: sweep all drawn strings, removing any whose removal lowers the error, until
//       a sweep removes nothing;
//   stop when a round (after the first) changes nothing.
// Error checks are counted (evals) exactly as in our algorithms: one per d_add or d_rem.
// Output: strings.txt and the JSON summary of core.h::finish, as for our algorithms.
//   eq8_core <target 512 png> --out <dir> [--threads <cap>] [--seed <s>] [--full 1]
// --full 1: the addition step as published, a full scan of all strings before each
// addition (same picks as the lazy queue, up to ties; used to count the published work).
#include "core.h"

using namespace sx;

int main(int argc, char** argv) {
    Clock ck;
    auto A = parse(argc, argv);
    init(A.target);
    int rounds = 0;
    long added = 0, removed = 0;
    bool changed = true, cap_hit = false;
    // --rounds N: round limit (default 30, as in every run up to 2026-11-28; the paper's
    // baseline since 2026-11-28 runs to convergence with a limit no run reaches)
    const int max_rounds = A.kv.count("rounds") ? std::stoi(A.kv["rounds"]) : 30;
    while (changed && rounds < max_rounds) {
        changed = false; ++rounds;
        if (A.kv.count("full")) {
            // as published: score every string that is off before each single addition
            while (true) {
                int best = -1; double bd = 0;
                for (int e = 0; e < NE; ++e)
                    if (!on[e]) { double d = d_add(e); if (d < bd) { bd = d; best = e; } }
                if (best < 0) break;
                if (n_on >= A.cap) { cap_hit = true; break; }
                add(best); ++added; changed = true;
            }
        }
        std::priority_queue<std::pair<double, int>> pq;  // max of improvement
        if (!A.kv.count("full"))
        for (int e = 0; e < NE; ++e)
            if (!on[e]) { double d = d_add(e); if (d < 0) pq.push({-d, e}); }
        while (!pq.empty()) {
            int e = pq.top().second; pq.pop();
            double d = d_add(e);
            if (d >= 0) continue;
            if (!pq.empty() && -d < pq.top().first) { pq.push({-d, e}); continue; }
            if (n_on >= A.cap) { cap_hit = true; break; }
            add(e); ++added; changed = true;
        }
        for (bool rm = true; rm;) {
            rm = false;
            for (int e = 0; e < NE; ++e)
                if (on[e] && d_rem(e) < 0) { rem(e); ++removed; rm = true; changed = true; }
        }
        std::fprintf(stderr, "round %d: +%ld -%ld, %d strings, E %.3f, %ld evals, %.1f s\n", rounds, added, removed,
                     n_on, error(), evals, ck.cpu());
        if (rounds > 1 && !changed) break;
    }
    char extra[160];
    std::snprintf(extra, sizeof extra, "\"rounds\": %d, \"added\": %ld, \"removed\": %ld", rounds, added, removed);
    finish(A, ck, cap_hit, extra);
}
