// Eq. (1) with change marks (the paper's exact variant); source: analysis/birsak_compare/candidates/queue/24_changed_only/changed_only.cpp, include path only changed.
// Candidate 24: changed only. Their final method, Eq. (8), exactly as search/eq8_core.cpp
// runs it (lazy greedy additions, removal sweeps in string order until a sweep removes
// nothing, rounds until a round after the first changes nothing, at most 30), with two
// exact shortcuts that skip error checks whose answer is already known:
//
//  1. A string's error change depends only on the coverage masks (C1, C2) of the 512 px
//     blocks it crosses. Each string keeps the value of its last check. After a string is
//     drawn or taken out, every string through a block whose C1 or C2 changed is marked
//     (an index from each block to the strings through it). An unmarked string's value is
//     bit-for-bit what a new check would return, so it is used without a check: in the
//     rescan at the start of every round, in the lazy re-checks, and in the removal
//     sweeps. Not used during the additions of round 1, where almost every value changes
//     between checks (the marks would cost more than they save); every string is marked
//     at the end of that step.
//  2. 25,097 strings have exactly the same pixels as a lower tangent string of their pin
//     pair (round 1's duplicate list). They are never checked or drawn: a twin always has
//     the same error change, and once one is drawn the other's is zero.
//
// Error checks (evals) are counted as in eq8_core: one per d_add or d_rem actually made.
// A value taken from a string's last check is not a new check and is not counted.
// Same strings as eq8_core up to which twin is drawn, so the same error.
//   changed_only <target 512 png> --out <dir> --threads <cap> --seed <s>
// Single threaded; the seed is not used (eq8_core is deterministic).
#include "core.h"

using namespace sx;

// ---------------------------------------------------------------- exact duplicate strings
static std::vector<uint8_t> dup;
static bool same_px(int a, int b) {
    uint32_t la = OFF[a + 1] - OFF[a], lb = OFF[b + 1] - OFF[b];
    if (la != lb) return false;
    for (uint32_t k = 0; k < la; ++k)
        if (SB[OFF[a] + k] != SB[OFF[b] + k] || SM[OFF[a] + k] != SM[OFF[b] + k]) return false;
    return true;
}
static int find_dups() {
    dup.assign(NE, 0);
    int n = 0;
    for (int p = 0; p < NE; p += 4)
        for (int v = 1; v < 4; ++v)
            for (int u = 0; u < v; ++u)
                if (!dup[p + u] && same_px(p + u, p + v)) { dup[p + v] = 1; ++n; break; }
    return n;
}

// ---------------------------------------------------------------- marks
static std::vector<uint32_t> IOFF;  // block b: strings IST[IOFF[b] .. IOFF[b+1]-1] cross it
static std::vector<int> IST;
static std::vector<uint8_t> dirty;  // 1 = value unknown, a new check is needed
static std::vector<double> val;     // last check: d_add if off, d_rem if on
static bool track = false;          // marks kept up to date?
static std::vector<uint64_t> o1, o2;
static long marked = 0;

static void build_index() {
    IOFF.assign(size_t(LO) * LO + 1, 0);
    for (int e = 0; e < NE; ++e)
        if (!dup[e])
            for (uint32_t k = OFF[e]; k < OFF[e + 1]; ++k) ++IOFF[SB[k] + 1];
    for (size_t b = 0; b < size_t(LO) * LO; ++b) IOFF[b + 1] += IOFF[b];
    IST.resize(IOFF.back());
    std::vector<uint32_t> pos(IOFF.begin(), IOFF.end() - 1);
    for (int e = 0; e < NE; ++e)
        if (!dup[e])
            for (uint32_t k = OFF[e]; k < OFF[e + 1]; ++k) IST[pos[SB[k]]++] = e;
}

// draw or take out string e; mark every string through a block whose C1 or C2 changed
static void change(int e, bool draw) {
    const uint32_t k0 = OFF[e], k1 = OFF[e + 1];
    if (track) {
        o1.resize(k1 - k0); o2.resize(k1 - k0);
        for (uint32_t k = k0; k < k1; ++k) { o1[k - k0] = C1[SB[k]]; o2[k - k0] = C2[SB[k]]; }
    }
    if (draw) add(e); else rem(e);
    if (track)
        for (uint32_t k = k0; k < k1; ++k) {
            uint32_t b = SB[k];
            if (C1[b] == o1[k - k0] && C2[b] == o2[k - k0]) continue;
            for (uint32_t j = IOFF[b]; j < IOFF[b + 1]; ++j) dirty[IST[j]] = 1;
            marked += IOFF[b + 1] - IOFF[b];
        }
    dirty[e] = 1;  // its status changed: its value is not known
}

static long skip_scan = 0, skip_lazy = 0, skip_sweep = 0;
static inline double add_val(int e, long& skip) {  // e off
    if (track && !dirty[e]) { ++skip; return val[e]; }
    double d = d_add(e);
    val[e] = d; dirty[e] = 0;
    return d;
}
static inline double rem_val(int e) {  // e on
    if (track && !dirty[e]) { ++skip_sweep; return val[e]; }
    double d = d_rem(e);
    val[e] = d; dirty[e] = 0;
    return d;
}

int main(int argc, char** argv) {
    Clock ck;
    auto A = parse(argc, argv);
    init(A.target);
    const int ndup = find_dups();
    build_index();
    dirty.assign(NE, 1);
    val.assign(NE, 0.0);
    std::fprintf(stderr, "init: %d duplicate strings skipped, index %zu entries, %.1f s\n", ndup, IST.size(), ck.cpu());
    int rounds = 0;
    long added = 0, removed = 0;
    bool changed = true, cap_hit = false;
    // --rounds N: round limit (default 30, as in every run up to 2026-11-28; the paper's
    // baseline since 2026-11-28 runs to convergence with a limit no run reaches)
    const int max_rounds = A.kv.count("rounds") ? std::stoi(A.kv["rounds"]) : 30;
    while (changed && rounds < max_rounds) {
        changed = false; ++rounds;
        std::priority_queue<std::pair<double, int>> pq;  // max of improvement
        for (int e = 0; e < NE; ++e)
            if (!on[e] && !dup[e]) { double d = add_val(e, skip_scan); if (d < 0) pq.push({-d, e}); }
        while (!pq.empty()) {
            int e = pq.top().second; pq.pop();
            double d = add_val(e, skip_lazy);
            if (d >= 0) continue;
            if (!pq.empty() && -d < pq.top().first) { pq.push({-d, e}); continue; }
            if (n_on >= A.cap) { cap_hit = true; break; }
            change(e, true); ++added; changed = true;
        }
        if (!track) { std::fill(dirty.begin(), dirty.end(), 1); track = true; }  // after round 1's additions
        for (bool rm = true; rm;) {
            rm = false;
            for (int e = 0; e < NE; ++e)
                if (on[e] && rem_val(e) < 0) { change(e, false); ++removed; rm = true; changed = true; }
        }
        std::fprintf(stderr, "round %d: +%ld -%ld, %d strings, E %.3f, %ld evals, skipped %ld %ld %ld, %.1f s\n", rounds,
                     added, removed, n_on, error(), evals, skip_scan, skip_lazy, skip_sweep, ck.cpu());
        if (rounds > 1 && !changed) break;
    }
    char extra[320];
    std::snprintf(extra, sizeof extra,
                  "\"rounds\": %d, \"added\": %ld, \"removed\": %ld, \"dups\": %d, \"skip_scan\": %ld, "
                  "\"skip_lazy\": %ld, \"skip_sweep\": %ld, \"marked\": %ld",
                  rounds, added, removed, ndup, skip_scan, skip_lazy, skip_sweep, marked);
    finish(A, ck, cap_hit, extra);
}
