// Candidate 19: quick ruin. Candidate 18's fast descent, cut to one build's worth of
// checks, then 450 of candidate 04's ruin-and-recreate steps with the repairs done by the
// fast tier check, then a short tier polish near what the steps changed. Aimed at beating
// Eq. (18) by more than S12 does, at the same speed (more than 10x faster than Eq. (18)).
//
//   1. as candidate 16: decreasing-threshold greedy build (tau *= 0.9 per level, each
//      level one scan in string order, the last level accepts any gain), then drop strings
//      that no longer help;
//   2. as candidate 18: descent over a queue of drawn strings (removal cost computed
//      without changing the picture; strings near it tried in four tiers, the first tier
//      with a move that lowers the error giving its best move; strings within 1 pin of a
//      change join the queue again; during the first sweep a string whose removal cost is
//      below 2% of the mean error per drawn string only gets the removal test; threshold
//      additions and one removal pass when the queue is empty), but stopped once its checks
//      reach one build's error evaluations instead of five;
//   3. 450 ruin-and-recreate steps as in candidate 04: pick a disc where the error is large
//      (centre drawn with probability ~ squared block error, radius 2 to 8 px at 512,
//      log-uniform), take out every drawn string through it, rebuild with the exact
//      best-first greedy over all strings through the disc, repair every string the
//      rebuild drew, drop strings that no longer help, keep the step only if the total
//      error fell (else undo it exactly). New: the repair of a string is step 2's tier
//      check (exact, without redrawing) instead of 04's best shift within 2 pins with the
//      string erased and redrawn, and the strings through the disc are found with a
//      line-distance test before 04's exact segment test;
//   4. polish: step 2's descent (queue, tier checks, additions, removal pass) starting
//      from the drawn strings within 1 pin of a string the kept steps changed, for at most
//      one build's error evaluations.
// Each of the 130,560 strings that has exactly the same pixels as a lower tangent string
// of its pin pair (25,097 strings: the two crossing tangents of most long chords differ by
// less than a pixel) is never evaluated or drawn: its error change always equals its
// twin's, and candidates 16-18 never draw it.
// Budget: never add while n_on >= --threads. Single threaded, deterministic per seed.
#include "../moves.h"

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

// ---------------------------------------------------------------- undo log of a step
static std::vector<int> undo;  // applied operations: e = added, -e-1 = removed
static bool logging = false;
static long ops = 0;           // strings drawn or taken out
static void do_add(int e) { add(e); ++ops; if (logging) undo.push_back(e); }
static void do_rem(int e) { rem(e); ++ops; if (logging) undo.push_back(-e - 1); }
static void rollback() {
    for (size_t k = undo.size(); k-- > 0;) {
        int o = undo[k];
        if (o >= 0) rem(o); else add(-o - 1);
        ++ops;
    }
    undo.clear();
}

// ---------------------------------------------------------------- virtual removal (16)
static std::vector<uint32_t> vst;  // block stamp of the string taken out virtually
static std::vector<uint64_t> vc1;  // C1 of that block without the string
static uint32_t vep = 0;

// error change of removing drawn string a, without changing the state; vadd(b) then gives
// the error change of adding b to the state without a
static double vrem(int a) {
    ++vep; ++evals;
    double ds = 0;
    for (uint32_t k = OFF[a], ke = OFF[a + 1]; k < ke; ++k) {
        uint32_t bl = SB[k];
        uint64_t c1 = C1[bl], only = SM[k] & c1 & ~C2[bl], n1 = c1 & ~only;
        vst[bl] = vep; vc1[bl] = n1;
        if (only) { double t = T64[bl], x0 = pc(c1) - t, x1 = pc(n1) - t; ds += x1 * x1 - x0 * x0; }
    }
    return ds / 4096.0;
}
static double vadd(int b) {
    ++evals;
    double ds = 0;
    for (uint32_t k = OFF[b], ke = OFF[b + 1]; k < ke; ++k) {
        uint32_t bl = SB[k];
        uint64_t c1 = vst[bl] == vep ? vc1[bl] : C1[bl];
        int n = pc(SM[k] & ~c1);
        if (n) { double x = pc(c1) - T64[bl]; ds += n * (2 * x + n); }
    }
    return ds / 4096.0;
}

// ---------------------------------------------------------------- threshold additions (16)
// decreasing-threshold greedy, each level one scan in string order; gains only fall while
// strings are added, so a string whose last gain is below tau is skipped without a check
static std::vector<double> gain;
static std::vector<int> cand;
static int tg_scan(int cap, double eps, double floor_rel) {
    if (n_on >= cap) { cap_hit = true; return 0; }
    gain.resize(NE);
    cand.clear();
    double top = 0;
    for (int e = 0; e < NE; ++e) {
        if (on[e] || dup[e]) continue;
        double g = -d_add(e);
        if (g > 1e-12) { gain[e] = g; cand.push_back(e); top = std::max(top, g); }
    }
    if (cand.empty()) return 0;
    double tau = top;
    const double floor = top * floor_rel;
    int added = 0;
    for (;;) {
        size_t w = 0;
        for (size_t q = 0; q < cand.size(); ++q) {
            int e = cand[q];
            if (gain[e] >= tau) {
                double g = -d_add(e);
                if (g <= 1e-12) continue;  // never helps again during these additions
                if (g >= tau) {
                    if (n_on >= cap) { cap_hit = true; return added; }
                    do_add(e); ++added;
                    continue;
                }
                gain[e] = g;
            }
            cand[w++] = e;
        }
        cand.resize(w);
        if (tau == 0 || cand.empty()) break;
        tau *= 1 - eps;
        if (tau < floor) tau = 0;
    }
    return added;
}

// one removal pass over the drawn strings in random order
static int rem_once(std::mt19937_64& rng) {
    auto L = on_list();
    std::shuffle(L.begin(), L.end(), rng);
    int removed = 0;
    for (int e : L) if (d_rem(e) < -1e-12) { do_rem(e); ++removed; }
    return removed;
}

// ---------------------------------------------------------------- tier check (16, 18)
// pin offsets (end 1, end 2) of the four tiers
static const int TIER[4][12][2] = {
    {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}},
    {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}},
    {{2, 0}, {-2, 0}, {0, 2}, {0, -2}},
    {{2, 1}, {2, -1}, {-2, 1}, {-2, -1}, {1, 2}, {-1, 2}, {1, -2}, {-1, -2}, {2, 2}, {2, -2}, {-2, 2}, {-2, -2}}};
static const int TN[4] = {5, 4, 4, 12};
static std::vector<uint32_t> pst;  // pin-pair stamp: each pair is tried once per check
static uint32_t pep = 0;
static double theta = 0;     // removal cost below which a string skips the tiers
static bool skip_on = true;  // first sweep only
static int cap_n = 0;        // the budget
static long skipped = 0, found[5] = {0, 0, 0, 0, 0};  // moves from tiers 1-4, removals

// best move of drawn string a in the first tier that has one; applies it; returns the new
// string (-1 = removed, a = unchanged)
static int check(int a) {
    double da = vrem(a);
    if (skip_on && da <= theta && n_on < cap_n) {  // nearly redundant: only removal is tried
        ++skipped;
        if (da < -1e-12) { ++found[4]; do_rem(a); return -1; }
        return a;
    }
    double best = 0; int pick = a;
    if (da < -1e-12) { best = da; pick = -1; }
    ++pep;
    const int i = PA[a], j = PB[a];
    int t = 0;
    for (; t < 4; ++t) {
        for (int q = 0; q < TN[t]; ++q) {
            int u = (i + TIER[t][q][0] + P) % P, w = (j + TIER[t][q][1] + P) % P;
            if (u == w) continue;
            int key = u < w ? u * P + w : w * P + u;
            if (pst[key] == pep) continue;
            pst[key] = pep;
            int b0 = BASE[u * P + w];
            for (int v = 0; v < 4; ++v) {
                int b = b0 + v;
                if (b == a || on[b] || dup[b]) continue;
                double d = da + vadd(b);
                if (d < best - 1e-12) { best = d; pick = b; }
            }
        }
        if (pick != a) break;
    }
    if (pick == a) return a;
    ++found[pick < 0 ? 4 : t];
    do_rem(a);
    if (pick >= 0) do_add(pick);
    return pick;
}

// ---------------------------------------------------------------- queue descent (16, 18)
struct DescentStats { long checks = 0, moves = 0; int drains = 0, sweeps = 0; bool capped = false; };
static void descent(std::vector<int> queue, bool full, long ev_cap, int cap, std::mt19937_64& rng,
                    std::vector<uint8_t>& dirty, DescentStats& S, const Clock& ck, const char* tag) {
    const double eps = 0.1, floor_rel = 1e-3;
    auto sweep_order = [&]() {  // drawn strings in index order, from a start set by the seed
        std::vector<int> L = on_list();
        if (!L.empty()) std::rotate(L.begin(), L.begin() + long(rng() % L.size()), L.end());
        return L;
    };
    for (int e : queue) dirty[e] = 1;
    size_t head = 0;
    std::vector<uint8_t> was;
    for (;;) {
        const long moves0 = S.moves;
        while (head < queue.size()) {
            if (evals >= ev_cap) { S.capped = true; break; }
            int a = queue[head++];
            if (!dirty[a]) continue;
            dirty[a] = 0;
            if (!on[a]) continue;
            ++S.checks;
            int b = check(a);
            if (b == a) continue;
            ++S.moves;
            mark_near(a, 1, dirty, queue);
            if (b >= 0) mark_near(b, 1, dirty, queue);
        }
        ++S.drains;
        was = on;
        int ad = tg_scan(cap, eps, floor_rel);
        int rm = rem_once(rng);
        skip_on = false;
        std::fprintf(stderr, "%s drain %d%s: %ld checks, %ld moves, +%d -%d, %d strings, E %.3f, %ld evals, %.1f s\n",
                     tag, S.drains, full ? " (full sweep)" : "", S.checks, S.moves, ad, rm, n_on, error(), evals,
                     ck.cpu());
        if (S.capped || (full && S.moves == moves0 && ad == 0 && rm == 0)) break;
        for (; head < queue.size(); ++head) dirty[queue[head]] = 0;
        queue.clear(); head = 0;
        for (int e = 0; e < NE; ++e)
            if (on[e] != was[e]) mark_near(e, 1, dirty, queue);  // includes e itself if drawn
        full = queue.empty();
        if (full) {
            ++S.sweeps;
            queue = sweep_order();
            for (int e : queue) dirty[e] = 1;
        }
    }
    for (; head < queue.size(); ++head) dirty[queue[head]] = 0;  // left over at the cap
}

// ---------------------------------------------------------------- ruin and recreate (04)
static inline double seg_dist(const pm::Seg& s, double x, double y) {
    double dx = s.x2 - s.x1, dy = s.y2 - s.y1, L2 = dx * dx + dy * dy;
    double t = std::clamp(((x - s.x1) * dx + (y - s.y1) * dy) / L2, 0.0, 1.0);
    double ex = s.x1 + t * dx - x, ey = s.y1 + t * dy - y;
    return std::sqrt(ex * ex + ey * ey);
}
static std::vector<float> LNX, LNY, LNC;  // unit normal and offset of each string's line
static void prep_lines() {
    LNX.resize(NE); LNY.resize(NE); LNC.resize(NE);
    for (int e = 0; e < NE; ++e) {
        const pm::Seg& s = pm::EDGES[e];
        double dx = s.x2 - s.x1, dy = s.y2 - s.y1, L = std::hypot(dx, dy);
        double nx = -dy / L, ny = dx / L;
        LNX[e] = float(nx); LNY[e] = float(ny); LNC[e] = float(nx * s.x1 + ny * s.y1);
    }
}

int main(int argc, char** argv) {
    Clock ck;
    auto A = parse(argc, argv);
    init(A.target);
    const int ndup = find_dups();
    prep_lines();
    std::mt19937_64 rng(A.seed);
    std::uniform_real_distribution<double> U(0, 1);
    const double eps = 0.1, floor_rel = 1e-3, skip_rel = 0.02;
    const double d_cap = 1.0, p_cap = 1.0;       // descent and polish checks, in builds
    const double rmin = 16, rmax = 64;           // disc radius in 4096 px (2 to 8 px at 512)
    const long steps = 450;
    cap_n = A.cap;
    vst.assign(LO * LO, 0); vc1.assign(LO * LO, 0); pst.assign(P * P, 0);
    std::fprintf(stderr, "init: %d duplicate strings skipped, %.1f s\n", ndup, ck.cpu());

    // 1. build
    const int built = tg_scan(A.cap, eps, floor_rel);
    const long ev_build = evals;
    const double E_built = error();
    const int removed0 = rem_pass(rng);
    theta = skip_rel * error() / std::max(1, n_on);
    std::fprintf(stderr, "build: %d strings, -%d, E %.3f (built %.3f), %ld evals, %.1f s\n", built, removed0, error(),
                 E_built, ev_build, ck.cpu());

    // 2. tier descent for one build's worth of checks
    std::vector<uint8_t> dirty(NE, 0);
    DescentStats D;
    {
        std::vector<int> q = on_list();
        if (!q.empty()) std::rotate(q.begin(), q.begin() + long(rng() % q.size()), q.end());
        descent(q, true, evals + long(d_cap * double(ev_build)), A.cap, rng, dirty, D, ck, "descent");
    }
    const double E_desc = error();
    std::fprintf(stderr, "descent: E %.3f, %d strings, %ld evals, %.1f s\n", E_desc, n_on, evals, ck.cpu());

    // 3. ruin and recreate
    std::vector<double> cdf(LO * LO);
    std::vector<int> cands, ruined, fresh, changed;
    std::vector<uint8_t> chg_mark(NE, 0);
    long accepted = 0, n_cand = 0, n_ruin = 0, n_fresh = 0;
    double E = error();
    skip_on = false;
    for (long it = 0; it < steps; ++it) {
        if (it % 50 == 0) {
            double acc = 0;
            for (int b = 0; b < LO * LO; ++b) {
                if (M[b]) { double x = pc(C1[b]) - T64[b]; acc += x * x; }
                cdf[b] = acc;
            }
        }
        int b = int(std::lower_bound(cdf.begin(), cdf.end(), U(rng) * cdf.back()) - cdf.begin());
        b = std::min(b, LO * LO - 1);
        double cx = (b % LO) * 8.0 + 8 * U(rng), cy = double(b / LO) * 8.0 + 8 * U(rng);
        double r = rmin * std::pow(rmax / rmin, U(rng));
        const float fx = float(cx), fy = float(cy), fr = float(r + 0.05);  // margin above float rounding
        cands.clear(); ruined.clear(); fresh.clear(); undo.clear();
        for (int e = 0; e < NE; ++e) {
            if (std::fabs(LNX[e] * fx + LNY[e] * fy - LNC[e]) >= fr) continue;  // its line passes farther than r
            if (seg_dist(pm::EDGES[e], cx, cy) >= r) continue;
            if (on[e]) ruined.push_back(e);
            if (!dup[e]) cands.push_back(e);
        }
        if (cands.empty()) continue;
        n_cand += long(cands.size()); n_ruin += long(ruined.size());
        logging = true;
        for (int e : ruined) do_rem(e);
        // recreate: exact best-first greedy over the strings through the disc
        std::priority_queue<std::pair<double, int>> pq;
        for (int e : cands) { double g = -d_add(e); if (g > 1e-12) pq.push({g, e}); }
        while (!pq.empty()) {
            int e = pq.top().second; pq.pop();
            double g = -d_add(e);
            if (g <= 1e-12) continue;
            if (!pq.empty() && g < pq.top().first) { pq.push({g, e}); continue; }
            if (n_on >= A.cap) { cap_hit = true; break; }
            do_add(e); fresh.push_back(e);
        }
        n_fresh += long(fresh.size());
        // repair: tier check of every new string, then drop strings that no longer help
        for (int a : fresh) if (on[a]) check(a);
        for (size_t k = 0; k < undo.size(); ++k) {
            int o = undo[k];
            if (o >= 0 && on[o] && d_rem(o) < -1e-12) do_rem(o);
        }
        logging = false;
        double En = error();
        if (En < E - 1e-9) {
            E = En; ++accepted;
            for (int o : undo) { int e = o >= 0 ? o : -o - 1; if (!chg_mark[e]) { chg_mark[e] = 1; changed.push_back(e); } }
            undo.clear();
        } else rollback();
        if ((it + 1) % 50 == 0)
            std::fprintf(stderr, "step %ld: E %.3f, %d strings, accepted %ld, %ld evals, %.1f s\n", it + 1, E, n_on,
                         accepted, evals, ck.cpu());
    }
    const double E_lns = error();
    std::fprintf(stderr, "ruin and recreate: %ld steps, %ld kept, E %.3f, per step %.0f candidates, %.0f taken out, "
                 "%.0f drawn, %.1f s\n", steps, accepted, E_lns, double(n_cand) / double(steps),
                 double(n_ruin) / double(steps), double(n_fresh) / double(steps), ck.cpu());

    // 4. polish near what the kept steps changed
    DescentStats Q;
    {
        std::vector<int> q;
        std::vector<uint8_t> mark(NE, 0);
        for (int e : changed) mark_near(e, 1, mark, q);  // drawn strings within 1 pin, e itself if drawn
        descent(q, q.empty(), evals + long(p_cap * double(ev_build)), A.cap, rng, dirty, Q, ck, "polish");
    }
    char extra[700];
    std::snprintf(extra, sizeof extra,
                  "\"built\": %d, \"E_built\": %.4f, \"removed\": %d, \"ev_build\": %ld, \"E_desc\": %.4f, "
                  "\"checks\": %ld, \"skipped\": %ld, \"moves\": %ld, \"steps\": %ld, \"kept\": %ld, \"E_lns\": %.4f, "
                  "\"polish_checks\": %ld, \"polish_moves\": %ld, \"ops\": %ld, \"dups\": %d",
                  built, E_built, removed0, ev_build, E_desc, D.checks, skipped, D.moves, steps, accepted, E_lns,
                  Q.checks, Q.moves, ops, ndup);
    finish(A, ck, cap_hit, extra);
}
