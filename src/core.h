// Shared state for the search attempts (analysis/birsak_compare/search).
//
// Picture model and error are those of pinmodel.inc, included unchanged (verbatim copy
// of pins/pinmodel.inc, checksum in copied_files.sha256): 256 pins, 4 tangent strings
// per pin pair, strings drawn 1 px wide at 4096 with Bresenham, clamped (opaque),
// box-filtered to 512, squared error to the 512 px target inside the circle.
//
// For speed, each string is stored once as the list of 512 px blocks it crosses inside
// the circle, with a 64-bit mask of the fine pixels it covers in each block (from the
// same Bresenham pixels as pm::bresenham). Per block the state keeps two masks: fine
// pixels covered at least once (C1) and at least twice (C2), plus per-pixel counts.
// Then the exact error change of adding or removing a string is a popcount per block.
// Blocks outside the circle never enter the error, so they are left out. Every result
// is scored outside, by `birsak render_strings` and run_compare.rms.
#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <vector>

constexpr double PI = 3.14159265358979323846;
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#include "pinmodel.inc"

namespace sx {
using pm::LO;
using pm::P;
using pm::Z;

static int NE = 0;                       // number of strings (130,560)
static std::vector<uint8_t> PA, PB, PV;  // pins (PA < PB) and tangent variant of each string
static std::vector<int> BASE;            // BASE[i * P + j]: first of the 4 strings of pins i, j
static std::vector<uint32_t> OFF;        // string e: crossings OFF[e] .. OFF[e+1]-1
static std::vector<uint32_t> SB;         // block of each crossing (inside the circle only)
static std::vector<uint64_t> SM;         // fine pixels of the string in that block
static std::vector<uint64_t> C1, C2;     // per block: fine pixels covered >= 1, >= 2 times
static std::vector<uint8_t> cnt;         // strings covering each fine pixel (block * 64 + bit)
static std::vector<double> T64;          // 64 x target ink per block
static std::vector<uint8_t> M;           // 512 px circle mask
static std::vector<uint8_t> on;          // string drawn?
static int n_on = 0;
static int max_on = 0;                   // most strings drawn at any time
static long evals = 0;                   // error-change evaluations (work counter)

static inline int pc(uint64_t m) { return __builtin_popcountll(m); }

static void init(const std::string& target) {
    pm::init(target);  // target, mask, strings (same order as birsak.cpp and euler.py)
    NE = int(pm::EDGES.size());
    PA.resize(NE); PB.resize(NE); PV.resize(NE);
    BASE.assign(P * P, -1);
    int e = 0;
    for (int i = 0; i < P; ++i)
        for (int j = i + 1; j < P; ++j) {
            BASE[i * P + j] = BASE[j * P + i] = e;
            for (int v = 0; v < 4; ++v, ++e) { PA[e] = uint8_t(i); PB[e] = uint8_t(j); PV[e] = uint8_t(v); }
        }
    if (e != NE) { std::cerr << "string count mismatch\n"; std::exit(1); }
    T64.resize(LO * LO);
    M.resize(LO * LO);
    for (int i = 0; i < LO * LO; ++i) { T64[i] = 64.0 * pm::tgt[i]; M[i] = pm::mask[i]; }
    OFF.assign(NE + 1, 0);
    SB.clear(); SM.clear();
    SB.reserve(60000000); SM.reserve(60000000);
    std::vector<uint8_t> seen(LO * LO, 0);
    for (int s = 0; s < NE; ++s) {
        OFF[s] = uint32_t(SB.size());
        int cur = -1; uint64_t m = 0;
        size_t first = SB.size();
        pm::bresenham(pm::EDGES[s], [&](int q) {
            int b = ((q >> 15) << 9) | ((q & 4095) >> 3);
            if (b != cur) {
                if (cur >= 0 && M[cur]) { SB.push_back(uint32_t(cur)); SM.push_back(m); }
                cur = b; m = 0;
            }
            m |= 1ull << ((((q >> 12) & 7) << 3) | (q & 7));
        });
        if (cur >= 0 && M[cur]) { SB.push_back(uint32_t(cur)); SM.push_back(m); }
        // a digital line is monotone, so it meets each block in one run: check it
        for (size_t k = first; k < SB.size(); ++k) {
            if (seen[SB[k]]) { std::cerr << "block met twice by string " << s << "\n"; std::exit(1); }
            seen[SB[k]] = 1;
        }
        for (size_t k = first; k < SB.size(); ++k) seen[SB[k]] = 0;
    }
    OFF[NE] = uint32_t(SB.size());
    C1.assign(LO * LO, 0); C2.assign(LO * LO, 0);
    cnt.assign(size_t(LO) * LO * 64, 0);
    on.assign(NE, 0);
    n_on = 0;
}

// error change (in E units) if string e is added; e must be off
static inline double d_add(int e) {
    ++evals;
    double ds = 0;
    for (uint32_t k = OFF[e], kend = OFF[e + 1]; k < kend; ++k) {
        uint32_t b = SB[k];
        uint64_t c1 = C1[b];
        int n = pc(SM[k] & ~c1);
        if (n) { double a = pc(c1) - T64[b]; ds += n * (2 * a + n); }
    }
    return ds / 4096.0;
}

// error change if string e is removed; e must be on
static inline double d_rem(int e) {
    ++evals;
    double ds = 0;
    for (uint32_t k = OFF[e], kend = OFF[e + 1]; k < kend; ++k) {
        uint32_t b = SB[k];
        uint64_t c1 = C1[b];
        int n = pc(SM[k] & c1 & ~C2[b]);
        if (n) { double a = pc(c1) - T64[b]; ds += n * (n - 2 * a); }
    }
    return ds / 4096.0;
}

static void add(int e) {
    for (uint32_t k = OFF[e]; k < OFF[e + 1]; ++k) {
        uint32_t b = SB[k];
        for (uint64_t m = SM[k]; m; m &= m - 1) {
            int bit = __builtin_ctzll(m);
            uint8_t& c = cnt[(size_t(b) << 6) | bit];
            if (c == 255) { std::cerr << "coverage count overflow\n"; std::exit(2); }
            if (c == 0) C1[b] |= 1ull << bit;
            else if (c == 1) C2[b] |= 1ull << bit;
            ++c;
        }
    }
    on[e] = 1; if (++n_on > max_on) max_on = n_on;
}

static void rem(int e) {
    for (uint32_t k = OFF[e]; k < OFF[e + 1]; ++k) {
        uint32_t b = SB[k];
        for (uint64_t m = SM[k]; m; m &= m - 1) {
            int bit = __builtin_ctzll(m);
            uint8_t& c = cnt[(size_t(b) << 6) | bit];
            --c;
            if (c == 0) C1[b] &= ~(1ull << bit);
            else if (c == 1) C2[b] &= ~(1ull << bit);
        }
    }
    on[e] = 0; --n_on;
}

static double error() {
    double s = 0;
    for (int i = 0; i < LO * LO; ++i) if (M[i]) { double a = pc(C1[i]) - T64[i]; s += a * a; }
    return s / 4096.0;
}

static int n_mask() { int n = 0; for (int i = 0; i < LO * LO; ++i) n += M[i]; return n; }

static std::vector<int> on_list() {
    std::vector<int> L;
    L.reserve(n_on);
    for (int e = 0; e < NE; ++e) if (on[e]) L.push_back(e);
    return L;
}

// strings whose pins are within R of the pins of string a (both ends), all 4 variants
static void neighbours(int a, int R, std::vector<int>& out) {
    out.clear();
    int i = PA[a], j = PB[a];
    for (int di = -R; di <= R; ++di)
        for (int dj = -R; dj <= R; ++dj) {
            int u = (i + di + P) % P, w = (j + dj + P) % P;
            if (u == w) continue;
            int b0 = BASE[u * P + w];
            for (int v = 0; v < 4; ++v) if (b0 + v != a) out.push_back(b0 + v);
        }
}

// --------------------------------------------------------------------------- CLI and output
struct Args {
    std::string target, out;
    int cap = 130560;
    int seed = 7;
    std::map<std::string, std::string> kv;  // attempt parameters (--key value)
    double num(const std::string& k, double d) const { auto it = kv.find(k); return it == kv.end() ? d : std::stod(it->second); }
};

static Args parse(int argc, char** argv) {
    Args A;
    for (int i = 1; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "--out" && i + 1 < argc) A.out = argv[++i];
        else if (s == "--threads" && i + 1 < argc) A.cap = std::stoi(argv[++i]);
        else if (s == "--seed" && i + 1 < argc) A.seed = std::stoi(argv[++i]);
        else if (s.rfind("--", 0) == 0 && i + 1 < argc) A.kv[s.substr(2)] = argv[++i];
        else if (s[0] != '-') A.target = s;
        else { std::cerr << "unknown option " << s << "\n"; std::exit(1); }
    }
    if (A.target.empty() || A.out.empty()) {
        std::cerr << "usage: " << argv[0] << " <target 512 png> --out <dir> --threads <cap> --seed <s>\n";
        std::exit(1);
    }
    return A;
}

static double cpu_now() {
    timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

struct Clock {
    std::chrono::steady_clock::time_point w0 = std::chrono::steady_clock::now();
    double c0 = cpu_now();
    double wall() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(); }
    double cpu() const { return cpu_now() - c0; }
};

// write strings.txt and print the one-line JSON summary (last line of stdout)
static void finish(const Args& A, const Clock& ck, bool cap_hit, const std::string& extra = "") {
    std::filesystem::create_directories(A.out);
    std::ofstream f((std::filesystem::path(A.out) / "strings.txt").string());
    for (int e = 0; e < NE; ++e) if (on[e]) f << e << "\n";
    f.close();
    double E = error();
    std::printf("{\"lines\": %ld, \"strings\": %d, \"max_on\": %d, \"seconds\": %.2f, \"cpu\": %.2f, "
                "\"cap_hit\": %d, \"E\": %.6f, \"rms_model\": %.6f%s%s}\n",
                evals, n_on, max_on, ck.wall(), ck.cpu(), cap_hit ? 1 : 0, E, std::sqrt(E / n_mask()),
                extra.empty() ? "" : ", ", extra.c_str());
    std::fflush(stdout);
}
}  // namespace sx
