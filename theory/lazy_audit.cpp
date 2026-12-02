// Audit of lazy evaluation in the greedy baseline (src/eq1_baseline.cpp), for the revision.
// The search is eq1_baseline's lazy path unchanged: the same picks, removals and rounds, so
// the same strings and RMS. Only extra read-only gain evaluations are added, to count:
//   pops      strings taken from the top of the lazy queue
//   rises     pops whose fresh gain exceeds the stored gain (a gain that rose, which
//             Proposition 1 allows only through blocks the string would over-darken);
//             size as a share of the fresh gain, (fresh - stored) / fresh, in (0, 1]
//   cond_fail strings in the queue at the start of a round that cross a block they would
//             over-darken (Delta_b > 2 a_b, the condition of Proposition 1 fails)
//   audits    every 50th addition, a full scan of all undrawn strings: is the lazy pick a
//             string of largest gain? (wrong = some string gains more; gap = the shortfall
//             as a share of the best gain, (best - pick) / best, in (0, 1); gap10 = gap > 10%)
// Output: one JSON line on stdout. The extra evaluations are not part of any work count.
//   lazy_audit <target 512 png> [--rounds N] [--every K]
#include "../src/core.h"

using namespace sx;

// does adding e over-darken a block it crosses? (n > 2 * (64 t_b - covered))
static bool over_darkens(int e) {
    for (uint32_t k = OFF[e]; k < OFF[e + 1]; ++k) {
        uint32_t b = SB[k];
        uint64_t c1 = C1[b];
        int n = pc(SM[k] & ~c1);
        if (n && n > 2.0 * (T64[b] - pc(c1))) return true;
    }
    return false;
}

int main(int argc, char** argv) {
    Clock ck;
    auto A = parse(argc, argv);
    init(A.target);
    const int max_rounds = A.kv.count("rounds") ? std::stoi(A.kv["rounds"]) : 30;
    const long every = A.kv.count("every") ? std::stol(A.kv["every"]) : 50;
    long pops = 0, rises = 0, queued = 0, cond_fail = 0, audits = 0, wrong = 0, gap10 = 0;
    long added = 0, removed = 0;
    double rise_rel_sum = 0, gap_rel_max = 0, gap_rel_sum = 0;
    int rounds = 0;
    bool changed = true;
    while (changed && rounds < max_rounds) {
        changed = false; ++rounds;
        std::priority_queue<std::pair<double, int>> pq;
        for (int e = 0; e < NE; ++e)
            if (!on[e]) {
                double d = d_add(e);
                if (d < 0) { pq.push({-d, e}); ++queued; cond_fail += over_darkens(e); }
            }
        while (!pq.empty()) {
            double stored = pq.top().first;
            int e = pq.top().second; pq.pop();
            double d = d_add(e);
            ++pops;
            if (-d > stored * (1 + 1e-12)) { ++rises; rise_rel_sum += (-d - stored) / -d; }
            if (d >= 0) continue;
            if (!pq.empty() && -d < pq.top().first) { pq.push({-d, e}); continue; }
            if (n_on >= A.cap) break;
            if (added % every == 0) {  // is this lazy pick a best string?
                ++audits;
                double best = 0;
                for (int f = 0; f < NE; ++f)
                    if (!on[f] && f != e) best = std::max(best, -d_add(f));
                if (best > -d * (1 + 1e-12)) {
                    ++wrong;
                    double gap = (best + d) / best;
                    gap_rel_sum += gap; gap_rel_max = std::max(gap_rel_max, gap);
                    gap10 += gap > 0.1;
                }
            }
            add(e); ++added; changed = true;
        }
        for (bool rm = true; rm;) {
            rm = false;
            for (int e = 0; e < NE; ++e)
                if (on[e] && d_rem(e) < 0) { rem(e); ++removed; rm = true; changed = true; }
        }
        if (rounds > 1 && !changed) break;
    }
    std::printf("{\"rounds\": %d, \"added\": %ld, \"removed\": %ld, \"strings\": %d, \"E\": %.9f, "
                "\"pops\": %ld, \"rises\": %ld, \"rise_rel_mean\": %.6g, \"queued\": %ld, \"cond_fail\": %ld, "
                "\"audits\": %ld, \"wrong\": %ld, \"gap10\": %ld, \"gap_rel_mean\": %.6g, \"gap_rel_max\": %.6g, \"cpu\": %.1f}\n",
                rounds, added, removed, n_on, error(), pops, rises, rises ? rise_rel_sum / rises : 0.0, queued,
                cond_fail, audits, wrong, gap10, wrong ? gap_rel_sum / wrong : 0.0, gap_rel_max, ck.cpu());
    // strings drawn, for the check against the baseline's own run
    std::ofstream o(A.out.empty() ? std::string("/dev/null") : A.out + "/strings.txt");
    for (int e = 0; e < NE; ++e) if (on[e]) o << e << "\n";
}
