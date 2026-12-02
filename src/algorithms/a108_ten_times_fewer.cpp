// (Base, candidate 125 sampled_pairs:) aimed at condition C (a change within about +-2% of Eq. (8) with at least 10x fewer
// checks, at most about 0.76M per picture). Candidate 46 (+2.70% at 0.88M, the most check-efficient start we have)
// with the pin-pair facts learned since: the sampled build draws from one stand-in string per pin pair (variant 1,
// the outer tangent Eq. (8) uses most for single strings; variant 0 if 1 is a twin), 32,640 candidates instead of
// 105,463 near-duplicate strings, and a drawn string brings the other variants of its pair into the pool; the
// best-first scans check, for addition, only the stand-in of an undrawn pair and the undrawn variants of a drawn one;
// and the scans repeat until the checks reach the budget (--budget, default 0.75M, 10.1x fewer than eq8_core) instead
// of stopping after 3. Values are reused while no block they read has changed (exact), as in candidate 46.
// Everything else as candidate 46 (its description follows).
// Candidate 130 (sample4): aimed at condition C (within about +-2% of Eq. (8) with at least 10x fewer checks).
// Candidate 125 (+2.78% at 0.75M, the best at 10x) with 4 random candidates per string drawn in the sampled build
// instead of 24. Stochastic greedy needs about (candidates / strings to draw) x ln(1/eps) samples per step to stay
// within eps of the greedy choice; here 32,640 pin-pair candidates for about 18,000 strings gives a ratio of 1.8,
// so 8 samples leave eps near 0.01 while 24 cost 3x the checks: candidate 125's build spends 0.50M of its 0.75M.
// The saved checks go to more best-first scans, the most efficient step we have (Alan Turing, candidate 125:
// about 330 off the error for the first 0.11M checks).
// Everything else as candidate 125 (its description follows).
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
    budget = long(A.num("budget", 0.75e6));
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
    auto cand = [&](int e) {  // checked in the scans: drawn strings, stand-ins of undrawn pairs, variants of drawn pairs
        if (dup[e]) return false;
        if (on[e]) return true;
        const int p0 = e & ~3;
        const bool drawn = on[p0] || on[p0 + 1] || on[p0 + 2] || on[p0 + 3];
        return drawn || e == (dup[p0 + 1] ? p0 : p0 + 1);
    };
    while (evals < budget) {
        ++scans;
        for (int e = 0; e < NE && evals < budget; ++e) if (cand(e)) { double d = value(e); if (d < 0) pq.push({-d, e}); }
        if (pq.empty()) break;
        long changes = 0;
        while (!pq.empty() && evals < budget) {
            const int e = pq.top().second; pq.pop();
            const double d = value(e);
            if (d >= 0) continue;
            if (!pq.empty() && -d < pq.top().first) { pq.push({-d, e}); continue; }
            if (!on[e] && n_on >= A.cap) { cap_hit = true; continue; }
            const bool was_on = on[e];
            change(e, !was_on);
            ++changes;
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
        std::fprintf(stderr, "scan %d done: %d strings, E %.3f, %ld evals, %.1f s\n", scans, n_on, error(), evals, ck.cpu());
        if (changes == 0) break;  // a scan that changed nothing: a local optimum of these moves
    }
    char extra[200];
    std::snprintf(extra, sizeof extra, "\"scans\": %d, \"added\": %ld, \"removed\": %ld, \"skip_val\": %ld, \"dups\": %d",
                  scans, added, removed, skip_val, ndup);
    finish(A, ck, cap_hit, extra);
}
