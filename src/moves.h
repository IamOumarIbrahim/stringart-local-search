// Building blocks shared by later attempts (attempt 1 keeps its own copy of the first
// four). All moves are exact on the model of core.h.
#pragma once
#include "core.h"

namespace sx {
static bool cap_hit = false;

// decreasing-threshold greedy: add any string whose gain is at least tau; lower tau by
// 1 - eps per level; below floor_rel of the first tau, accept any gain
static int tg_add(int cap, double eps, double floor_rel) {
    if (n_on >= cap) { cap_hit = true; return 0; }  // at the cap: nothing can be added
    std::priority_queue<std::pair<double, int>> pq;
    for (int e = 0; e < NE; ++e)
        if (!on[e]) { double g = -d_add(e); if (g > 1e-12) pq.push({g, e}); }
    if (pq.empty()) return 0;
    double tau = pq.top().first, floor = tau * floor_rel;
    int added = 0;
    while (!pq.empty()) {
        while (!pq.empty() && pq.top().first >= tau) {
            if (n_on >= cap) { cap_hit = true; return added; }
            int e = pq.top().second; pq.pop();
            double g = -d_add(e);
            if (g > 1e-12 && g >= tau) { add(e); ++added; }
            else if (g > 1e-12) pq.push({g, e});
        }
        if (tau == 0) break;
        tau *= 1 - eps;
        if (tau < floor) tau = 0;
    }
    return added;
}

static int rem_pass(std::mt19937_64& rng) {
    int removed = 0;
    for (bool ch = true; ch;) {
        ch = false;
        auto L = on_list();
        std::shuffle(L.begin(), L.end(), rng);
        for (int e : L) if (d_rem(e) < -1e-12) { rem(e); ++removed; ch = true; }
    }
    return removed;
}

// replace each drawn string by the best string whose end pins are within R pins
static int shift_pass(int R, std::mt19937_64& rng) {
    auto L = on_list();
    std::shuffle(L.begin(), L.end(), rng);
    std::vector<int> nb;
    int moved = 0;
    for (int a : L) {
        if (!on[a]) continue;
        double da = d_rem(a);
        rem(a);
        double best = 0; int pick = a;
        if (da < best - 1e-12) { best = da; pick = -1; }
        neighbours(a, R, nb);
        for (int b : nb) {
            if (on[b]) continue;
            double d = da + d_add(b);
            if (d < best - 1e-12) { best = d; pick = b; }
        }
        if (pick == a) add(a);
        else { if (pick >= 0) add(pick); ++moved; }
    }
    return moved;
}

// remove / shift (R = 1, 2) / add rounds until a round lowers E by less than tol
static int descent(int cap, std::mt19937_64& rng, double eps, double floor_rel, int max_rounds, double tol,
                   const Clock& ck, const char* tag) {
    int rounds = 0;
    for (; rounds < max_rounds; ++rounds) {
        double Eb = error();
        int r = rem_pass(rng);
        int s1 = shift_pass(1, rng);
        int s2 = shift_pass(2, rng);
        int a = tg_add(cap, eps, floor_rel);
        double Ea = error();
        std::fprintf(stderr, "%s round %d: -%d, shift %d+%d, +%d, %d strings, E %.3f, %.1f s\n",
                     tag, rounds + 1, r, s1, s2, a, n_on, Ea, ck.cpu());
        if (r + s1 + s2 + a == 0 || (Eb - Ea) < tol * Eb) { ++rounds; break; }
    }
    return rounds;
}

// exact error change of replacing drawn string a by undrawn string b, without applying it
static std::vector<uint32_t> stamp;
static std::vector<uint64_t> c1s;
static uint32_t epoch = 0;
static double d_shift(int a, int b) {
    if (stamp.empty()) { stamp.assign(LO * LO, 0); c1s.assign(LO * LO, 0); }
    ++epoch; evals += 2;
    double ds = 0;
    for (uint32_t k = OFF[a]; k < OFF[a + 1]; ++k) {
        uint32_t bl = SB[k];
        uint64_t c1 = C1[bl], only = SM[k] & c1 & ~C2[bl], n1 = c1 & ~only;
        stamp[bl] = epoch; c1s[bl] = n1;
        if (only) { double t = T64[bl], x0 = pc(c1) - t, x1 = pc(n1) - t; ds += x1 * x1 - x0 * x0; }
    }
    for (uint32_t k = OFF[b]; k < OFF[b + 1]; ++k) {
        uint32_t bl = SB[k];
        uint64_t c1 = stamp[bl] == epoch ? c1s[bl] : C1[bl], n1 = c1 | SM[k];
        if (n1 != c1) { double t = T64[bl], x0 = pc(c1) - t, x1 = pc(n1) - t; ds += x1 * x1 - x0 * x0; }
    }
    return ds / 4096.0;
}

// drawn strings as a list with O(1) insert, erase and random pick
struct OnSet {
    std::vector<int> v, pos;
    void build() { v = on_list(); pos.assign(NE, -1); for (size_t i = 0; i < v.size(); ++i) pos[v[i]] = int(i); }
    void ins(int e) { pos[e] = int(v.size()); v.push_back(e); }
    void del(int e) { int i = pos[e], l = v.back(); v[i] = l; pos[l] = i; v.pop_back(); pos[e] = -1; }
};
}  // namespace sx

// ------------------------------------------------------------------ pencils and pivots
namespace sx {
static std::vector<double> PX, PY;  // pin centres, 4096 px coordinates

static void pins_init() {
    PX.resize(P); PY.resize(P);
    for (int k = 0; k < P; ++k) {
        double t = 2 * PI * k / P;
        PX[k] = Z / 2.0 + (Z / 2.0 - 8.0) * std::cos(t);
        PY[k] = Z / 2.0 + (Z / 2.0 - 8.0) * std::sin(t);
    }
}

static int pin_at(double x, double y) {
    double a = std::atan2(y - Z / 2.0, x - Z / 2.0);
    if (a < 0) a += 2 * PI;
    return int(std::lround(a / (2 * PI) * P)) % P;
}

// strings through point (x, y): for each pin, the far end of the line through the
// point; per pin pair the tangent string closest to the point
struct Pencil {
    std::vector<uint32_t> seen;
    uint32_t mark = 0;
    void through(double x, double y, std::vector<int>& out) {
        if (seen.empty()) seen.assign(NE / 4, 0);
        out.clear(); ++mark;
        const double c = Z / 2.0, R = Z / 2.0 - 8.0;
        for (int i = 0; i < P; ++i) {
            double dx = x - PX[i], dy = y - PY[i], L = std::hypot(dx, dy);
            if (L < 1e-6) continue;
            dx /= L; dy /= L;
            double ox = PX[i] - c, oy = PY[i] - c, b = ox * dx + oy * dy, cc = ox * ox + oy * oy - R * R;
            double t = -b + std::sqrt(std::max(0.0, b * b - cc));
            int j = pin_at(PX[i] + t * dx, PY[i] + t * dy);
            if (j == i) continue;
            int b0 = BASE[i * P + j];
            if (seen[b0 / 4] == mark) continue;
            seen[b0 / 4] = mark;
            int best = b0; double bd = 1e300;
            for (int v = 0; v < 4; ++v) {
                const auto& s = pm::EDGES[b0 + v];
                double ex = s.x2 - s.x1, ey = s.y2 - s.y1;
                double d = std::abs((x - s.x1) * ey - (y - s.y1) * ex) / std::hypot(ex, ey);
                if (d < bd) { bd = d; best = b0 + v; }
            }
            out.push_back(best);
        }
    }
};

// block where drawn string a is most useful: most negative removal term
static int anchor(int a) {
    double best = 1e300; int bb = -1;
    for (uint32_t k = OFF[a]; k < OFF[a + 1]; ++k) {
        uint32_t bl = SB[k];
        uint64_t c1 = C1[bl];
        int n = pc(SM[k] & c1 & ~C2[bl]);
        if (!n) continue;
        double x = pc(c1) - T64[bl], d = n * (n - 2 * x);
        if (d < best) { best = d; bb = int(bl); }
    }
    return bb;
}
}  // namespace sx

// ------------------------------------------------------------------ queue-driven shift descent
// Same moves as shift_pass (replace a drawn string by the best string whose end pins are
// within R pins, or just remove it), but a string is looked at again only if a move
// happened near it (both end pins within D of a moved string's pins). Ends with full
// passes over all drawn strings, so the result is a local optimum of these moves.
namespace sx {
static void mark_near(int a, int D, std::vector<uint8_t>& dirty, std::vector<int>& queue) {
    int i = PA[a], j = PB[a];
    for (int di = -D; di <= D; ++di)
        for (int dj = -D; dj <= D; ++dj) {
            int u = (i + di + P) % P, w = (j + dj + P) % P;
            if (u == w) continue;
            int b0 = BASE[u * P + w];
            for (int v = 0; v < 4; ++v)
                if (on[b0 + v] && !dirty[b0 + v]) { dirty[b0 + v] = 1; queue.push_back(b0 + v); }
        }
}

// best replacement of drawn string a (or removal); applies it; returns the new string
// (-1 = removed, a = unchanged)
static int best_shift(int a, int R, std::vector<int>& nb) {
    double da = d_rem(a);
    rem(a);
    double best = 0; int pick = a;
    if (da < best - 1e-12) { best = da; pick = -1; }
    neighbours(a, R, nb);
    for (int b : nb) {
        if (on[b]) continue;
        double d = da + d_add(b);
        if (d < best - 1e-12) { best = d; pick = b; }
    }
    if (pick == a) add(a);
    else if (pick >= 0) add(pick);
    return pick;
}

static long queue_descent(int cap, int R, int D, std::mt19937_64& rng, double eps, double floor_rel,
                          const Clock& ck, const char* tag, int max_full = 6) {
    std::vector<uint8_t> dirty(NE, 0);
    std::vector<int> queue, nb;
    long moves = 0;
    for (int full = 0; full < max_full; ++full) {
        // every drawn string starts dirty in a full pass
        queue = on_list();
        std::shuffle(queue.begin(), queue.end(), rng);
        for (int e : queue) dirty[e] = 1;
        long pass_moves = 0;
        while (!queue.empty()) {
            size_t k = rng() % queue.size();
            int a = queue[k]; queue[k] = queue.back(); queue.pop_back();
            if (!on[a] || !dirty[a]) { dirty[a] = 0; continue; }
            dirty[a] = 0;
            int b = best_shift(a, R, nb);
            if (b == a) continue;
            ++pass_moves;
            mark_near(a, D, dirty, queue);
            if (b >= 0) { mark_near(b, D, dirty, queue); if (!dirty[b]) { dirty[b] = 1; queue.push_back(b); } }
        }
        // adds and removals the moves made possible
        int added = tg_add(cap, eps, floor_rel);
        int removed = rem_pass(rng);
        moves += pass_moves;
        std::fprintf(stderr, "%s full pass %d: %ld moves, +%d -%d, %d strings, E %.3f, %.1f s\n", tag, full + 1,
                     pass_moves, added, removed, n_on, error(), ck.cpu());
        if (pass_moves == 0 && added == 0 && removed == 0) break;
    }
    return moves;
}
}  // namespace sx
