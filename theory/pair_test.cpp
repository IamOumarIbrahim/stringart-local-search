// Property tests for the revision's theory (plan steps T1, T2, T4), against the exact error
// changes of core.h. Nothing here feeds a reported number: it checks that the formulas in
// theory/NOTES.md are right, on random and greedy-built states of real targets.
//
//   T1  (Prop. 1')  for an undrawn string s and any set T of undrawn strings (s not in T),
//                   g(s | x + T) <= sum_b max(g_b(s | x), 0)            (positive-part bound)
//   T2  pair interactions I = g(pair) - g(first) - g(second), per block, in fine-pixel counts
//       (A = covered pixels - 64 * target, i.e. 64 * excess ink; all terms / 4096):
//       add s, add t      I_b = -2 (n_s - o)(n_t - o) + o (2A + o)        o: new pixels shared
//       remove r1, r2     I_b = -2 p1 p2 + q (2A - 2 p1 - 2 p2 - q)       p: exclusive pixels,
//                                                                         q: pixels covered by
//                                                                            exactly r1 and r2
//       add s, remove r   I_b = 2 n (p - k) + k (2p - 2A - k)             k: pixels of s that
//                                                                            only r covers
//       sign claims:  add-add      I <= 0 unless some block has o > 0 and 2A + o > 0
//                     remove-rem.  I <= 0 unless some block has q > 0 and 2A > 2 p1 + 2 p2 + q
//                     add-remove   I >= 0 if every block has 2p - 2A >= k
//   T4  share of string pairs that cross a common 8 x 8 block (density of the linkage graph)
//
//   pair_test <target 512 png> [more targets ...]
#include "../src/moves.h"

using namespace sx;

static std::vector<uint32_t> stp;
static std::vector<uint64_t> msk;
static uint32_t ep = 0;
static void load(int e) {  // remember the block masks of string e
    ++ep;
    for (uint32_t k = OFF[e]; k < OFF[e + 1]; ++k) { stp[SB[k]] = ep; msk[SB[k]] = SM[k]; }
}
static inline uint64_t mask_of(uint32_t b) { return stp[b] == ep ? msk[b] : 0; }
static uint64_t exactly2(uint32_t b) {  // fine pixels covered by exactly two strings
    uint64_t m = 0;
    for (uint64_t c = C2[b]; c; c &= c - 1) {
        int bit = __builtin_ctzll(c);
        if (cnt[(size_t(b) << 6) | bit] == 2) m |= 1ull << bit;
    }
    return m;
}

struct Tally {
    long n = 0, identity_bad = 0, sign_bad = 0, positive = 0;
    double max_err = 0;
};

static void report(const char* name, const Tally& t) {
    std::printf("  %-34s trials %8ld  identity off %ld (max |err| %.2e)  sign claim broken %ld  I > 0 in %.3f%%\n",
                name, t.n, t.identity_bad, t.max_err, t.sign_bad, t.n ? 100.0 * t.positive / t.n : 0.0);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <target 512 png> ...\n", argv[0]); return 1; }
    const double tol = 1e-9;
    std::mt19937_64 rng(20261201);
    Tally T1, AA, RR, AR;
    long t1_rise = 0, t1_rise_prop1 = 0;
    double t1_tight = 0;
    bool linkage_done = false;

    for (int ti = 1; ti < argc; ++ti) {
        pm::EDGES.clear();  // pm::init appends the strings on every call
        init(argv[ti]);
        stp.assign(LO * LO, 0); msk.assign(LO * LO, 0);
        std::printf("%s\n", argv[ti]);

        if (!linkage_done) {  // T4: does not depend on the target
            long share = 0, pixel = 0, N = 2000000;
            std::uniform_int_distribution<int> U(0, NE - 1);
            for (long i = 0; i < N; ++i) {
                int a = U(rng), b = U(rng);
                if (a == b) { --i; continue; }
                load(a);
                bool hit = false, px = false;
                for (uint32_t k = OFF[b]; k < OFF[b + 1]; ++k)
                    if (stp[SB[k]] == ep) { hit = true; if (msk[SB[k]] & SM[k]) { px = true; break; } }
                share += hit; pixel += px;
            }
            std::printf("  T4 linkage: of %ld random string pairs, %.2f%% cross a common block, %.2f%% share a fine pixel\n",
                        N, 100.0 * share / N, 100.0 * pixel / N);
            linkage_done = true;
        }

        // states: random sets of several sizes, and the threshold-greedy build of A13 (a
        // near one-flip optimum), each tested in turn
        for (int st = 0; st < 5; ++st) {
            for (int e = 0; e < NE; ++e) if (on[e]) rem(e);
            const char* kind;
            if (st < 4) {
                const int K[4] = {1500, 6000, 15000, 40000};
                std::uniform_int_distribution<int> U(0, NE - 1);
                while (n_on < K[st]) { int e = U(rng); if (!on[e]) add(e); }
                kind = "random";
            } else {
                tg_add(NE, 0.1, 1e-3);
                rem_pass(rng);
                kind = "threshold greedy";
            }
            std::printf(" state %d (%s, %d strings, E %.3f)\n", st, kind, n_on, error());
            std::vector<int> offs, ons;
            for (int e = 0; e < NE; ++e) (on[e] ? ons : offs).push_back(e);
            std::uniform_int_distribution<size_t> Uoff(0, offs.size() - 1), Uon(0, ons.size() - 1);
            std::vector<int> nb;
            auto partner_off = [&](int s) {  // a nearby string half the time, else any
                if (rng() & 1) {
                    neighbours(s, 1 + int(rng() % 2), nb);
                    for (int tries = 0; tries < 8; ++tries) { int t = nb[rng() % nb.size()]; if (!on[t]) return t; }
                }
                int t; do t = offs[Uoff(rng)]; while (t == s); return t;
            };
            auto partner_on = [&](int r) {
                if (rng() & 1) {
                    neighbours(r, 1 + int(rng() % 3), nb);
                    std::vector<int> c;
                    for (int t : nb) if (on[t]) c.push_back(t);
                    if (!c.empty()) return c[rng() % c.size()];
                }
                int t; do t = ons[Uon(rng)]; while (t == r); return t;
            };

            const int trials = 20000;
            for (int it = 0; it < trials; ++it) {
                // ---- T1: positive-part bound under any set of additions
                {
                    int s = offs[Uoff(rng)];
                    double g0 = -d_add(s), ub = 0;
                    bool prop1 = true;  // Delta_b <= 2 a_b in every block (the paper's condition)
                    for (uint32_t k = OFF[s]; k < OFF[s + 1]; ++k) {
                        uint32_t b = SB[k];
                        int n = pc(SM[k] & ~C1[b]);
                        if (!n) continue;
                        double A = pc(C1[b]) - T64[b], gb = -n * (2 * A + n);
                        if (gb > 0) ub += gb;
                        if (gb < 0) prop1 = false;
                    }
                    ub /= 4096.0;
                    int m = 1 + int(rng() % 40);
                    std::vector<int> Tset;
                    for (int j = 0; j < m; ++j) { int t = partner_off(s); if (!on[t] && t != s) { add(t); Tset.push_back(t); } }
                    double g1 = -d_add(s);
                    for (int t : Tset) rem(t);
                    ++T1.n;
                    if (g1 > ub + tol) ++T1.sign_bad;
                    if (g1 > g0 + tol) {
                        ++t1_rise; ++T1.positive;
                        if (prop1) ++t1_rise_prop1;
                        if (ub > g0 + tol) t1_tight = std::max(t1_tight, (g1 - g0) / (ub - g0));
                    }
                }
                // ---- T2 add-add
                {
                    int s = offs[Uoff(rng)], t = partner_off(s);
                    load(t);
                    double I = 0; bool may_pos = false;
                    for (uint32_t k = OFF[s]; k < OFF[s + 1]; ++k) {
                        uint32_t b = SB[k];
                        uint64_t c1 = C1[b], Ns = SM[k] & ~c1, Nt = mask_of(b) & ~c1;
                        int ns = pc(Ns), nt = pc(Nt), o = pc(Ns & Nt);
                        double A = pc(c1) - T64[b];
                        I += -2.0 * (ns - o) * (nt - o) + o * (2 * A + o);
                        if (o > 0 && 2 * A + o > 0) may_pos = true;
                    }
                    I /= 4096.0;
                    double gt = -d_add(t);
                    add(s); double gt2 = -d_add(t); rem(s);
                    double Isim = gt2 - gt, err = std::fabs(Isim - I);
                    ++AA.n; AA.max_err = std::max(AA.max_err, err);
                    if (err > tol) ++AA.identity_bad;
                    if (!may_pos && Isim > tol) ++AA.sign_bad;
                    if (Isim > tol) ++AA.positive;
                }
                // ---- T2 remove-remove
                if (ons.size() > 2) {
                    int r1 = ons[Uon(rng)], r2 = partner_on(r1);
                    load(r2);
                    double I = 0; bool may_pos = false;
                    for (uint32_t k = OFF[r1]; k < OFF[r1 + 1]; ++k) {
                        uint32_t b = SB[k];
                        uint64_t c1 = C1[b], only = c1 & ~C2[b], m1 = SM[k], m2 = mask_of(b);
                        int p1 = pc(m1 & only), p2 = pc(m2 & only), q = pc(m1 & m2 & exactly2(b));
                        double A = pc(c1) - T64[b];
                        I += -2.0 * p1 * p2 + q * (2 * A - 2 * p1 - 2 * p2 - q);
                        if (q > 0 && 2 * A > 2 * p1 + 2 * p2 + q) may_pos = true;
                    }
                    I /= 4096.0;
                    double g2 = -d_rem(r2);
                    rem(r1); double g2b = -d_rem(r2); add(r1);
                    double Isim = g2b - g2, err = std::fabs(Isim - I);
                    ++RR.n; RR.max_err = std::max(RR.max_err, err);
                    if (err > tol) ++RR.identity_bad;
                    if (!may_pos && Isim > tol) ++RR.sign_bad;
                    if (Isim > tol) ++RR.positive;
                }
                // ---- T2 add-remove (a swap)
                if (!ons.empty()) {
                    int s = offs[Uoff(rng)], r;
                    if (rng() & 1) {  // a drawn string near s half the time
                        neighbours(s, 1 + int(rng() % 3), nb);
                        std::vector<int> c;
                        for (int t : nb) if (on[t]) c.push_back(t);
                        r = c.empty() ? ons[Uon(rng)] : c[rng() % c.size()];
                    } else r = ons[Uon(rng)];
                    load(r);
                    double I = 0; bool nonneg = true;
                    for (uint32_t k = OFF[s]; k < OFF[s + 1]; ++k) {
                        uint32_t b = SB[k];
                        uint64_t c1 = C1[b], Xr = mask_of(b) & c1 & ~C2[b];
                        int n = pc(SM[k] & ~c1), p = pc(Xr), kk = pc(SM[k] & Xr);
                        double A = pc(c1) - T64[b];
                        I += 2.0 * n * (p - kk) + kk * (2.0 * p - 2 * A - kk);
                        if (2.0 * p - 2 * A < kk) nonneg = false;
                    }
                    I /= 4096.0;
                    double gs = -d_add(s);
                    rem(r); double gs2 = -d_add(s); add(r);
                    double Isim = gs2 - gs, err = std::fabs(Isim - I);
                    ++AR.n; AR.max_err = std::max(AR.max_err, err);
                    if (err > tol) ++AR.identity_bad;
                    if (nonneg && Isim < -tol) ++AR.sign_bad;
                    if (Isim > tol) ++AR.positive;
                }
            }
        }
    }
    std::printf("\nsummary over all targets and states\n");
    report("T1 g(s|x+T) <= sum_b max(g_b,0)", T1);
    std::printf("  %-34s %ld of %ld trials; with the paper's condition (Prop. 1) %ld; largest rise / room %.3f\n",
                "T1 gains that rose", t1_rise, T1.n, t1_rise_prop1, t1_tight);
    report("T2 add-add", AA);
    report("T2 remove-remove", RR);
    report("T2 add-remove (swap)", AR);
    bool ok = !T1.sign_bad && !AA.identity_bad && !AA.sign_bad && !RR.identity_bad && !RR.sign_bad &&
              !AR.identity_bad && !AR.sign_bad && !t1_rise_prop1;
    std::printf("\n%s\n", ok ? "ALL CLAIMS HOLD" : "SOME CLAIM FAILS");
    return ok ? 0 : 1;
}
