// Candidate 154 (d_early_relax): aimed at target D (bar 0.126, candidate 152: 5.43x fewer checks, +0.308%). Candidate
// 152 with looser best-first scans early: a change applied at 0.5 x the next stored gain in the first 3 scans (while
// they also use stand-ins), 0.7 after. Cheap early, rich late is what took the bar from 0.184 to 0.126 (stand-ins in
// the first 3 scans).
// (Base, candidate 152 d_standin3:) aimed at target D (bar 0.139, candidate 149). Candidate 149 (5.33x fewer checks, +0.335%,
// D 0.139: stand-ins of undrawn pin pairs in the first 2 scans, all variants after) with stand-in candidates in the first 3 scans (instead of 2).
// (Base, candidate 149 d_early_standin:) aimed at target D (lowest % error per halving of checks at >= 5x fewer; bar 0.184,
// candidate 146). Candidate 146 (D 0.184) with the first two scans checking only the stand-in (variant 1) of an undrawn pin pair
// (plus the undrawn variants of drawn pairs), about half the value checks, while the error falls fast; all variants
// from the third scan on (c142, stand-ins throughout, ended at +0.843%: all variants matter late).
// (Base, candidate 146 b_stop36:) aimed at target D (lowest % error per halving of checks, at >= 5x fewer checks; bar 0.189,
// candidate 141). Candidate 141 (+0.439% at 5.00x) with a convergence stop. D = change / log2(eq8_core checks / checks)
// rewards checks saved as much as error removed: spending dL more checks lowers D only if the error falls faster than
// about change / (L ln2 log2 x), about 0.18 points of the mean change per 1M checks at c141's operating point (0.36%
// of E). Candidate 141 runs every picture to the cap. Here, at the start of every full scan, the relative fall of the
// error E since the previous full scan is divided by the checks spent; below 0.036% of E per 100k checks the run
// stops (still at most 1,519,000 checks per picture). Pictures that have settled stop early and save checks.
// (Base, candidate 141 b_pooled:) aimed at condition B (a tie with Eq. (8) or better with at most 1,519,307 checks).
// Candidate 138 (+0.540% at 5.03x fewer checks, the closest to condition B) with pooled scans: after a full scan,
// the next two recompute values only for candidates within 2 pins (both ends) of a string changed in the previous scan
// (adds, removals and shift moves), and every third scan is full; a full scan that changes nothing ends the run. A full
// value pass rechecks about 124k strings even when a scan changed a few hundred; c116's tester result supports pooling
// late passes (+1.005% against c110's +1.065%).
// (Base, candidate 138 b_combo:) aimed at condition B (a tie with Eq. (8) or better with at most 1,519,307 checks).
// Candidate 134 (+0.59% at 5.00x fewer checks, the closest to condition B) with the two changes that helped at 10x on
// the main track: 4 random candidates per string drawn in the build instead of 8 (c130 +1.96% against c129 +2.09%) and
// relaxed best-first scans, a change applied if its fresh gain is at least 0.7 x the next stored gain (c131 +1.99%).
// (Base, candidate 134 rich_5x:) aimed at condition B (a tie with Eq. (8) or better with at most 1,519,307 checks per picture).
// Candidate 133 (candidate 129 with the 1,519,000 budget) with richer moves, so the search can settle lower than an
// add/remove local optimum over stand-ins:
//  1. the best-first scans consider every distinct string for addition (all 4 variants of an undrawn pin pair, as Eq.
//     (8) does), not only the stand-in (variant 1); Eq. (8)'s single-string pairs use variants 0 and 3 too (Alan
//     Turing: 1,013 and 1,046 of 5,392);
//  2. after each scan, a lean shift pass over the drawn strings within 1 pin of that scan's changes: removal, the other
//     variants of the pair, one end moved by one pin with the same variant (at most 8 checks), the best that lowers
//     the error applied, and strings within 1 pin of a move checked again (candidate 110's moves, whose pipelines end
//     at +1.00% to +1.16% at 1.45M).
// (Base, candidate 133:)  aimed at condition B (a tie with Eq. (8) or better with at least 5x fewer checks: at most
// 1,519,307 per picture, a fifth of eq8_core's mean of 7,596,535 over the scored pictures). Candidate 129 (+2.09% at
// 0.75M, condition C met), the most check-efficient method on the main track, given the condition B budget: 1,519,000
// checks, so its best-first scans go on twice as long. The 1.45M group of lean pipelines ends at +1.00% to +1.16%.
// Everything else as candidate 129 (its description follows).
#include "../core.h"

using namespace sx;

// ---------------------------------------------------------------- twins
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

// ---------------------------------------------------------------- time stamps
// now: number of changes so far. ctime[x]: last change of a block x crosses (or of x's own
// status). vtime[x]: time of x's last value check (d_add if off, d_rem if on); the value is
// current iff ctime[x] <= vtime[x]. stime[x]: time of x's last shift check that found no move.
static std::vector<uint32_t> IOFF;
static std::vector<int> IST;
static std::vector<int64_t> ctime_, vtime_, stime_;
static std::vector<double> val;
static int64_t now_ = 1;
static bool track = false;
static std::vector<uint64_t> o1, o2;
static long ops = 0;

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

static void change(int e, bool draw) {
    const uint32_t k0 = OFF[e], k1 = OFF[e + 1];
    ++now_; ++ops;
    if (track) {
        o1.resize(k1 - k0); o2.resize(k1 - k0);
        for (uint32_t k = k0; k < k1; ++k) { o1[k - k0] = C1[SB[k]]; o2[k - k0] = C2[SB[k]]; }
    }
    if (draw) add(e); else rem(e);
    if (track)
        for (uint32_t k = k0; k < k1; ++k) {
            uint32_t b = SB[k];
            if (C1[b] == o1[k - k0] && C2[b] == o2[k - k0]) continue;
            for (uint32_t j = IOFF[b]; j < IOFF[b + 1]; ++j) ctime_[IST[j]] = now_;
        }
    ctime_[e] = now_;
    vtime_[e] = -1;
}
static inline bool current(int e) { return track && ctime_[e] <= vtime_[e]; }
static long skip_val = 0;
static inline double add_val(int e) {
    if (current(e)) { ++skip_val; return val[e]; }
    double d = d_add(e);
    val[e] = d; vtime_[e] = now_;
    return d;
}
static inline double rem_val(int e) {
    if (current(e)) { ++skip_val; return val[e]; }
    double d = d_rem(e);
    val[e] = d; vtime_[e] = now_;
    return d;
}

// ---------------------------------------------------------------- Eq. (8) round (as candidate 24)
static bool cap_hit = false;
static long budget = 750000;
static double pool_add = -1, pool_rem = -1;  // >= 0: pool step (skip stale strings whose last value was at least this)
static long pool_skips = 0;
static bool eq8_round(int cap, bool first, long& added, long& removed) {
    bool changed = false;
    std::priority_queue<std::pair<double, int>> pq;
    for (int e = 0; e < NE; ++e)
        if (!on[e] && !dup[e]) {
            if (pool_add >= 0 && !current(e) && vtime_[e] >= 0 && val[e] >= pool_add) { ++pool_skips; continue; }
            double d = add_val(e); if (d < 0) pq.push({-d, e});
        }
    while (!pq.empty()) {
        int e = pq.top().second; pq.pop();
        double d = add_val(e);
        if (d >= 0) continue;
        if (!pq.empty() && -d < pq.top().first) { pq.push({-d, e}); continue; }
        if (n_on >= cap) { cap_hit = true; break; }
        change(e, true); ++added; changed = true;
    }
    if (first && !track) { std::fill(ctime_.begin(), ctime_.end(), now_); track = true; }
    for (bool rm = true; rm;) {
        rm = false;
        for (int e = 0; e < NE; ++e)
            if (on[e]) {
                if (pool_rem >= 0 && !current(e) && vtime_[e] >= 0 && val[e] >= pool_rem) { ++pool_skips; continue; }
                if (rem_val(e) < 0) { change(e, false); ++removed; rm = true; changed = true; }
            }
    }
    return changed;
}

// ---------------------------------------------------------------- tier shift check
static std::vector<uint32_t> vst;
static std::vector<uint64_t> vc1;
static uint32_t vep = 0;
static std::vector<int> twin_;  // lower variant with the same pixels (twins only)
static double vrem(int a);
static double vadd(int b);
static long n_shift_checks = 0, n_shifts = 0;
// lean shift check of drawn string a; applies the best move that lowers the error; returns the new string (-1 removed)
static int lean_shift(int a) {
    ++n_shift_checks;
    const double da = vrem(a);
    double best = 0; int pick = a;
    if (da < -1e-12) { best = da; pick = -1; }
    auto tryb = [&](int b) {
        if (dup[b]) b = twin_[b];
        if (b < 0 || b == a || on[b]) return;
        const double d = da + vadd(b);
        if (d < best - 1e-12) { best = d; pick = b; }
    };
    const int p0 = a & ~3, v = a & 3;
    for (int u = p0; u < p0 + 4; ++u) if (u != a && !dup[u]) tryb(u);
    static const int SH[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    const int i = PA[a], j = PB[a];
    for (const auto& sh : SH) {
        const int x = (i + sh[0] + P) % P, y = (j + sh[1] + P) % P;
        if (x != y) tryb(BASE[x * P + y] + v);
    }
    if (pick == a) return a;
    ++n_shifts;
    change(a, false);
    if (pick >= 0) change(pick, true);
    return pick;
}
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
static const int TIER[4][12][2] = {
    {{0, 0}, {1, 0}, {-1, 0}, {0, 1}, {0, -1}},
    {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}},
    {{2, 0}, {-2, 0}, {0, 2}, {0, -2}},
    {{2, 1}, {2, -1}, {-2, 1}, {-2, -1}, {1, 2}, {-1, 2}, {1, -2}, {-1, -2}, {2, 2}, {2, -2}, {-2, 2}, {-2, -2}}};
static const int TN[4] = {5, 4, 4, 12};
static int ntiers = 4;
static double theta = 0;
static int cap_n = 0;
static long n_checks = 0, n_skip_shift = 0, n_moves = 0, n_light = 0;
static std::vector<int> nb_list;
static void tier_strings(int a, int t, std::vector<int>& out) {
    out.clear();
    const int i = PA[a], j = PB[a];
    for (int q = 0; q < TN[t]; ++q) {
        int u = (i + TIER[t][q][0] + P) % P, w = (j + TIER[t][q][1] + P) % P;
        if (u == w) continue;
        int b0 = BASE[u * P + w];
        for (int v = 0; v < 4; ++v) {
            int b = b0 + v;
            if (b != a && !dup[b]) out.push_back(b);
        }
    }
}
// may a's last "no move" answer have changed? (a, or a string a check reads, changed)
static bool stale_shift(int a) {
    if (stime_[a] < 0 || ctime_[a] > stime_[a]) return true;
    for (int t = 0; t < ntiers; ++t) {
        tier_strings(a, t, nb_list);
        for (int b : nb_list) if (ctime_[b] > stime_[a]) return true;
    }
    return false;
}
// best move of drawn string a in the first tier that has one; applies it
static int shift_check(int a) {
    ++n_checks;
    double da = vrem(a);
    double best = 0; int pick = a;
    if (da < -1e-12) { best = da; pick = -1; }
    if (da <= theta && n_on < cap_n) {  // nearly redundant: only removal is tried
        ++n_light;
    } else {
        for (int t = 0; t < ntiers && pick == a; ++t) {
            tier_strings(a, t, nb_list);
            for (int b : nb_list) {
                if (on[b]) continue;
                double d = da + vadd(b);
                if (d < best - 1e-12) { best = d; pick = b; }
            }
            if (pick != a) break;
        }
    }
    if (pick == a) { stime_[a] = now_; return a; }
    ++n_moves;
    change(a, false);
    if (pick >= 0) { change(pick, true); stime_[pick] = -1; }
    return pick;
}


// ---------------------------------------------------------------- threshold build (round 1's tg_scan, no twins)
static std::vector<double> gain;
static std::vector<int> cand;
static int tg_scan(int cap, double eps, double floor_rel) {
    gain.assign(NE, 0); cand.clear();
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
                if (g <= 1e-12) continue;
                if (g >= tau) {
                    if (n_on >= cap) { cap_hit = true; return added; }
                    change(e, true); ++added;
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
static inline int cdist(int u, int v) { int d = std::abs(u - v); return std::min(d, P - d); }
// drawn strings with both pins within D of string a's pins (and a itself if drawn)
static void near_drawn(int a, int D, std::vector<uint8_t>& inq, std::vector<int>& q) {
    int i = PA[a], j = PB[a];
    for (int di = -D; di <= D; ++di)
        for (int dj = -D; dj <= D; ++dj) {
            int u = (i + di + P) % P, w = (j + dj + P) % P;
            if (u == w) continue;
            int b0 = BASE[u * P + w];
            for (int v = 0; v < 4; ++v) { int b = b0 + v; if (on[b] && !inq[b]) { inq[b] = 1; q.push_back(b); } }
        }
}

// local Eq. (8) step: off strings within D pins of a changed string are scanned (marks reuse
// values), lazy additions among them, then removal checks of drawn strings near the changes
static bool local_step(int cap, const std::vector<int>& changed_s, int D, long& added, long& removed) {
    static std::vector<uint8_t> seen;
    if (seen.empty()) seen.assign(NE, 0);
    std::vector<int> cands;
    auto collect = [&](int a, bool want_on) {
        int i = PA[a], j = PB[a];
        for (int di = -D; di <= D; ++di)
            for (int dj = -D; dj <= D; ++dj) {
                int u = (i + di + P) % P, w = (j + dj + P) % P;
                if (u == w) continue;
                int b0 = BASE[u * P + w];
                for (int v = 0; v < 4; ++v) {
                    int b = b0 + v;
                    if (dup[b] || seen[b] || bool(on[b]) != want_on) continue;
                    seen[b] = 1; cands.push_back(b);
                }
            }
    };
    for (int a : changed_s) collect(a, false);
    for (int b : cands) seen[b] = 0;
    bool ch = false;
    std::priority_queue<std::pair<double, int>> pq;
    std::vector<int> adds;
    for (int e : cands) { double d = add_val(e); if (d < 0) pq.push({-d, e}); }
    while (!pq.empty()) {
        int e = pq.top().second; pq.pop();
        if (on[e]) continue;
        double d = add_val(e);
        if (d >= 0) continue;
        if (!pq.empty() && -d < pq.top().first) { pq.push({-d, e}); continue; }
        if (n_on >= cap) { cap_hit = true; break; }
        change(e, true); ++added; ch = true; adds.push_back(e);
    }
    cands.clear();
    std::vector<int> src = changed_s; src.insert(src.end(), adds.begin(), adds.end());
    for (int a : src) collect(a, true);
    for (int b : cands) seen[b] = 0;
    for (bool rm = true; rm;) {
        rm = false;
        for (int e : cands)
            if (on[e] && rem_val(e) < 0) { change(e, false); ++removed; rm = true; ch = true; }
    }
    return ch;
}



int main(int argc, char** argv) {
    Clock ck;
    auto A = parse(argc, argv);
    init(A.target);
    const int ndup = find_dups();
    build_index();
    vst.assign(LO * LO, 0); vc1.assign(LO * LO, 0);
    twin_.assign(NE, -1);
    for (int p = 0; p < NE; p += 4)
        for (int v = 1; v < 4; ++v)
            if (dup[p + v])
                for (int u = 0; u < v; ++u)
                    if (!dup[p + u] && same_px(p + u, p + v)) { twin_[p + v] = p + u; break; }
    budget = long(A.num("budget", 1519000));
    ctime_.assign(NE, 0); vtime_.assign(NE, -1); stime_.assign(NE, -1); val.assign(NE, 0.0);
    long added = 0, removed = 0;
    {
        const int S = int(A.num("S", 4));
        std::mt19937_64 rng(A.seed);
        std::vector<int> pool;
        std::vector<uint8_t> inpool(NE, 0);
        auto rep = [&](int q) { return dup[4 * q + 1] ? 4 * q : 4 * q + 1; };
        for (int q = 0; q < NE / 4; ++q) { pool.push_back(rep(q)); inpool[rep(q)] = 1; }
        std::vector<double> dv(S);
        while (!pool.empty() && n_on < A.cap) {
            const int s_ = int(std::min<size_t>(size_t(S), pool.size()));
            for (int t = 0; t < s_; ++t) std::swap(pool[t], pool[t + rng() % (pool.size() - t)]);
            int best = -1; double bd = 0;
            for (int t = 0; t < s_; ++t) { dv[t] = d_add(pool[t]); if (dv[t] < bd) { bd = dv[t]; best = t; } }
            const int pick = best >= 0 ? pool[best] : -1;
            for (int t = s_ - 1; t >= 0; --t)
                if (dv[t] >= 0 || t == best) { pool[t] = pool.back(); pool.pop_back(); }
            if (pick >= 0) {
                change(pick, true); ++added;
                for (int u = pick & ~3; u < (pick & ~3) + 4; ++u)  // the other variants of the pair join the pool
                    if (!on[u] && !dup[u] && !inpool[u]) { inpool[u] = 1; pool.push_back(u); }
            }
            if (evals >= budget) break;
        }
    }
    std::fill(ctime_.begin(), ctime_.end(), now_); track = true;
    for (bool rm = true; rm;) {
        rm = false;
        for (int e = 0; e < NE; ++e)
            if (on[e] && rem_val(e) < 0) { change(e, false); ++removed; rm = true; }
    }
    std::fprintf(stderr, "sampled build: %d strings, E %.3f, %ld evals, %.1f s\n", n_on, error(), evals, ck.cpu());
    auto value = [&](int e) { return on[e] ? rem_val(e) : add_val(e); };  // error change of flipping e
    std::priority_queue<std::pair<double, int>> pq;                     // key: -value (gain)
    int scans = 0;
    auto cand = [&](int e) {  // every distinct string from the third scan on; stand-ins before (candidate 149)
        if (dup[e]) return false;
        if (scans > 3) return true;
        if (on[e]) return true;
        const int p0 = e & ~3;
        const bool drawn = on[p0] || on[p0 + 1] || on[p0 + 2] || on[p0 + 3];
        return drawn || e == (dup[p0 + 1] ? p0 : p0 + 1);
    };
    double stop_E = 0; long stop_ev = 0;
    std::vector<int> scan_changed, last_changed;
    std::vector<uint8_t> nearp(NE / 4, 0);
    bool full = true;
    while (evals < budget) {
        ++scans;
        if (full) {  // convergence stop, measured from one full scan to the next
            const double En = error();
            if (stop_E > 0 && evals > stop_ev) {
                const double rate = (stop_E - En) / stop_E / double(evals - stop_ev) * 1e5;  // relative fall per 100k checks
                if (rate < 0.00036) { std::fprintf(stderr, "converged: %.6f per 100k checks\n", rate); break; }
            }
            stop_E = En; stop_ev = evals;
        }
        if (!full) {
            std::fill(nearp.begin(), nearp.end(), 0);
            for (int e : last_changed) {
                const int i0 = PA[e], j0 = PB[e];
                for (int di = -2; di <= 2; ++di)
                    for (int dj = -2; dj <= 2; ++dj) {
                        int u = (i0 + di + P) % P, w = (j0 + dj + P) % P;
                        if (u != w) nearp[BASE[u * P + w] >> 2] = 1;
                    }
            }
        }
        scan_changed.clear();
        for (int e = 0; e < NE && evals < budget; ++e) if (cand(e) && (full || nearp[e >> 2])) { double d = value(e); if (d < 0) pq.push({-d, e}); }
        if (pq.empty() && full) break;
        long changes = 0;
        while (!pq.empty() && evals < budget) {
            const int e = pq.top().second; pq.pop();
            const double d = value(e);
            if (d >= 0) continue;
            if (!pq.empty() && -d < (scans <= 3 ? 0.5 : 0.7) * pq.top().first) { pq.push({-d, e}); continue; }  // looser early
            if (!on[e] && n_on >= A.cap) { cap_hit = true; continue; }
            const bool was_on = on[e];
            change(e, !was_on);
            ++changes;
            scan_changed.push_back(e);
            if (was_on) ++removed; else ++added;
            const int i = PA[e], j = PB[e];
            for (int di = -1; di <= 1; ++di)
                for (int dj = -1; dj <= 1; ++dj) {
                    int u = (i + di + P) % P, w = (j + dj + P) % P;
                    if (u == w) continue;
                    int b0 = BASE[u * P + w];
                    for (int v = 0; v < 4; ++v) {
                        int b = b0 + v;
                        if (b == e || !cand(b)) continue;
                        double db = value(b);
                        if (db < 0) pq.push({-db, b});
                    }
                }
        }
        {  // lean shift pass near this scan's changes
            std::vector<int> q;
            std::vector<uint8_t> dq(NE, 0);
            auto near_drawn = [&](int e) {
                const int i0 = PA[e], j0 = PB[e];
                for (int di = -1; di <= 1; ++di)
                    for (int dj = -1; dj <= 1; ++dj) {
                        int u = (i0 + di + P) % P, w = (j0 + dj + P) % P;
                        if (u == w) continue;
                        const int b0 = BASE[u * P + w];
                        for (int t = 0; t < 4; ++t) if (on[b0 + t] && !dq[b0 + t]) { dq[b0 + t] = 1; q.push_back(b0 + t); }
                    }
            };
            for (int e : scan_changed) near_drawn(e);
            for (size_t h = 0; h < q.size() && evals < budget; ++h) {
                const int a2 = q[h];
                dq[a2] = 0;
                if (!on[a2]) continue;
                const int b2 = lean_shift(a2);
                if (b2 == a2) continue;
                ++changes;
                scan_changed.push_back(a2);
                if (b2 >= 0) scan_changed.push_back(b2);
                near_drawn(a2);
                if (b2 >= 0) near_drawn(b2);
            }
        }
        std::fprintf(stderr, "scan %d done: %d strings, E %.3f, %ld evals, %ld shifts, %.1f s\n", scans, n_on, error(), evals,
                     n_shifts, ck.cpu());
        if (changes == 0 && full) break;  // a full scan that changed nothing: a local optimum of these moves
        last_changed = scan_changed;
        full = changes == 0 || scans % 3 == 0;  // every third scan, and after a pooled one without changes, is full
    }
    char extra[200];
    std::snprintf(extra, sizeof extra, "\"scans\": %d, \"added\": %ld, \"removed\": %ld, \"skip_val\": %ld, \"dups\": %d",
                  scans, added, removed, skip_val, ndup);
    finish(A, ck, cap_hit, extra);
}
