// Reimplementation of the methods in Birsak, Rist, Wonka, Musialski,
// "String Art: Towards Computational Fabrication of String Images", EG 2018.
//
// Setup from the paper: circular canvas, p = 256 pins, pin width 2 mm on a 630 mm
// canvas (13 px at the 4096 px string grid), 4 tangent strings per pin pair
// (n = 4 * C(256,2) = 130,560), string grid Z = 4096, input 512 (s = 8x8).
// Image values are ink (darkness): 0 = white canvas, 1 = fully covered.
//
// Methods (--method):
//   eq1    real-valued least squares, A at 512 with Wu antialiasing (LSQR)
//   eq1r   eq1 rounded to binary, shown as C(A R(x))
//   eq3    real-valued least squares at 4096 against the upsampled target
//   eq3r   eq3 rounded to binary
//   eq4    binary greedy, ||C(Ax) - y||^2 at 512
//   eq5    binary greedy, ||C(Ãx) - Uy||^2 at 4096
//   eq7    binary greedy, ||D Ãx - y||_1 (no clamp)
//   eq8    binary greedy, ||D C(Ãx) - y||^2   (their final method, W = 1)
// Greedy: add the best string while the error falls, then remove strings while it
// falls, and alternate until neither helps (Section 5, Algorithm 1).
//
// Output: grey PNG at 512 (white = no ink) and a one-line JSON summary on stdout.
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <queue>
#include <cstdlib>
#include <string>
#include <vector>

static const int P = 256;
static const int Z = 4096;
static const int LO = 512;
static const double PIN_R = 6.5;  // half of the 13 px pin width

struct Seg { double x1, y1, x2, y2; };  // in Z coordinates
static std::vector<Seg> EDGES;

static void build_edges() {
    double c = Z / 2.0, R = Z / 2.0 - 8.0;
    std::vector<double> px(P), py(P);
    for (int k = 0; k < P; ++k) {
        double t = 2 * M_PI * k / P;
        px[k] = c + R * std::cos(t);
        py[k] = c + R * std::sin(t);
    }
    for (int i = 0; i < P; ++i)
        for (int j = i + 1; j < P; ++j) {
            double dx = px[j] - px[i], dy = py[j] - py[i], d = std::hypot(dx, dy);
            double ux = dx / d, uy = dy / d, nx = -uy, ny = ux;
            // two outer tangents
            for (int sgn : {1, -1})
                EDGES.push_back({px[i] + sgn * PIN_R * nx, py[i] + sgn * PIN_R * ny,
                                 px[j] + sgn * PIN_R * nx, py[j] + sgn * PIN_R * ny});
            // two inner (crossing) tangents
            double phi = std::asin(std::min(1.0, 2 * PIN_R / d));
            for (int sgn : {1, -1}) {
                double a = sgn * phi;
                double vx = ux * std::cos(a) - uy * std::sin(a), vy = ux * std::sin(a) + uy * std::cos(a);
                double mx = -vy, my = vx;
                EDGES.push_back({px[i] + PIN_R * mx, py[i] + PIN_R * my, px[j] - PIN_R * mx, py[j] - PIN_R * my});
            }
        }
}

// Bresenham at resolution res (coordinates scaled from Z). Calls f(index).
template <class F>
static void bresenham(const Seg& s, int res, F f) {
    double k = double(res) / Z;
    int x0 = int(std::floor(s.x1 * k)), y0 = int(std::floor(s.y1 * k));
    int x1 = int(std::floor(s.x2 * k)), y1 = int(std::floor(s.y2 * k));
    int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    while (true) {
        if (x0 >= 0 && y0 >= 0 && x0 < res && y0 < res) f(y0 * res + x0);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

// Xiaolin Wu antialiased line at resolution res. Calls f(index, weight).
template <class F>
static void wu(const Seg& s, int res, F f) {
    double k = double(res) / Z;
    double x0 = s.x1 * k - 0.5, y0 = s.y1 * k - 0.5, x1 = s.x2 * k - 0.5, y1 = s.y2 * k - 0.5;
    bool steep = std::abs(y1 - y0) > std::abs(x1 - x0);
    if (steep) { std::swap(x0, y0); std::swap(x1, y1); }
    if (x0 > x1) { std::swap(x0, x1); std::swap(y0, y1); }
    double grad = (x1 == x0) ? 1.0 : (y1 - y0) / (x1 - x0);
    auto plot = [&](int x, int y, double w) {
        if (steep) std::swap(x, y);
        if (x >= 0 && y >= 0 && x < res && y < res && w > 0) f(y * res + x, w);
    };
    int xs = int(std::round(x0)), xe = int(std::round(x1));
    for (int x = xs; x <= xe; ++x) {
        double y = y0 + grad * (x - x0);
        int yi = int(std::floor(y));
        double fr = y - yi;
        plot(x, yi, 1 - fr);
        plot(x, yi + 1, fr);
    }
}

static std::vector<double> load_ink(const char* path) {
    int w, h, c;
    unsigned char* d = stbi_load(path, &w, &h, &c, 1);
    if (!d || w != LO || h != LO) { fprintf(stderr, "need 512x512 input\n"); exit(1); }
    std::vector<double> y(LO * LO);
    for (int i = 0; i < LO * LO; ++i) y[i] = 1.0 - d[i] / 255.0;
    stbi_image_free(d);
    return y;
}

static std::vector<uint8_t> circle_mask(int res) {
    std::vector<uint8_t> m(res * res);
    double c = (res - 1) / 2.0, r2 = (res / 2.0) * (res / 2.0);
    for (int y = 0; y < res; ++y)
        for (int x = 0; x < res; ++x) m[y * res + x] = ((x - c) * (x - c) + (y - c) * (y - c)) <= r2;
    return m;
}

// bilinear upsampling U: 512 -> res
static std::vector<double> upsample(const std::vector<double>& y, int res) {
    std::vector<double> u(res * res);
    double k = double(LO) / res;
    for (int Y = 0; Y < res; ++Y)
        for (int X = 0; X < res; ++X) {
            double fx = (X + 0.5) * k - 0.5, fy = (Y + 0.5) * k - 0.5;
            int x0 = std::clamp(int(std::floor(fx)), 0, LO - 1), y0 = std::clamp(int(std::floor(fy)), 0, LO - 1);
            int x1 = std::min(x0 + 1, LO - 1), y1 = std::min(y0 + 1, LO - 1);
            double ax = std::clamp(fx - x0, 0.0, 1.0), ay = std::clamp(fy - y0, 0.0, 1.0);
            u[Y * res + X] = (1 - ay) * ((1 - ax) * y[y0 * LO + x0] + ax * y[y0 * LO + x1]) +
                             ay * ((1 - ax) * y[y1 * LO + x0] + ax * y[y1 * LO + x1]);
        }
    return u;
}

static void save_ink(const char* path, const std::vector<double>& ink) {
    std::vector<unsigned char> g(LO * LO);
    for (int i = 0; i < LO * LO; ++i)
        g[i] = (unsigned char)std::lround(255.0 * (1.0 - std::clamp(ink[i], 0.0, 1.0)));
    stbi_write_png(path, LO, LO, 1, g.data(), LO);
}

// box filter res -> 512
static std::vector<double> down(const std::vector<double>& hi, int res) {
    int s = res / LO;
    std::vector<double> lo(LO * LO, 0.0);
    for (int Y = 0; Y < res; ++Y)
        for (int X = 0; X < res; ++X) lo[(Y / s) * LO + X / s] += hi[Y * res + X];
    for (double& v : lo) v /= double(s * s);
    return lo;
}

// ------------------------------------------------------------------ least squares
// Linear operator over edges at resolution res: Wu (weights) or Bresenham (1).
struct LinOp {
    int res; bool aa; const std::vector<uint8_t>* mask;
    void A(const std::vector<double>& x, std::vector<double>& out) const {
        out.assign(size_t(res) * res, 0.0);
        for (size_t e = 0; e < EDGES.size(); ++e) {
            double v = x[e];
            if (v == 0) continue;
            if (aa) wu(EDGES[e], res, [&](int i, double w) { out[i] += v * w; });
            else bresenham(EDGES[e], res, [&](int i) { out[i] += v; });
        }
        for (size_t i = 0; i < out.size(); ++i) if (!(*mask)[i]) out[i] = 0;
    }
    void At(const std::vector<double>& u, std::vector<double>& out) const {
        out.assign(EDGES.size(), 0.0);
        #pragma omp parallel for schedule(dynamic, 256)
        for (long e = 0; e < long(EDGES.size()); ++e) {
            double acc = 0;
            if (aa) wu(EDGES[e], res, [&](int i, double w) { if ((*mask)[i]) acc += u[i] * w; });
            else bresenham(EDGES[e], res, [&](int i) { if ((*mask)[i]) acc += u[i]; });
            out[e] = acc;
        }
    }
};

static double norm(const std::vector<double>& v) { double s = 0; for (double a : v) s += a * a; return std::sqrt(s); }
static void scale(std::vector<double>& v, double k) { for (double& a : v) a *= k; }

static std::vector<double> lsqr(const LinOp& op, std::vector<double> b, int iters) {
    size_t n = EDGES.size();
    std::vector<double> x(n, 0.0), v, w, tmp;
    double beta = norm(b); scale(b, 1 / beta);
    std::vector<double>& u = b;
    op.At(u, v);
    double alpha = norm(v); scale(v, 1 / alpha);
    w = v;
    double phibar = beta, rhobar = alpha;
    for (int it = 0; it < iters; ++it) {
        op.A(v, tmp);
        for (size_t i = 0; i < u.size(); ++i) u[i] = tmp[i] - alpha * u[i];
        beta = norm(u); if (beta > 0) scale(u, 1 / beta);
        op.At(u, tmp);
        for (size_t i = 0; i < n; ++i) v[i] = tmp[i] - beta * v[i];
        alpha = norm(v); if (alpha > 0) scale(v, 1 / alpha);
        double rho = std::hypot(rhobar, beta), c = rhobar / rho, s = beta / rho;
        double theta = s * alpha; rhobar = -c * alpha;
        double phi = c * phibar; phibar = s * phibar;
        for (size_t i = 0; i < n; ++i) { x[i] += (phi / rho) * w[i]; w[i] = v[i] - (theta / rho) * w[i]; }
        if (phibar < 1e-6) break;
    }
    return x;
}

static std::vector<uint8_t> round_binary(const std::vector<double>& x) {
    double mn = *std::min_element(x.begin(), x.end());
    double mx = 0; for (double a : x) mx = std::max(mx, a - mn);
    std::vector<uint8_t> b(x.size());
    for (size_t i = 0; i < x.size(); ++i) b[i] = std::lround((x[i] - mn) / mx) >= 1;
    return b;
}

// ------------------------------------------------------------------ binary greedy
struct Greedy {
    int rres;          // raster resolution of the strings
    int eres;          // resolution the norm is taken at
    bool clamp;        // C operator (opaque string)
    bool l1;           // L1 instead of squared L2
    bool aa = false;   // Wu weights (Eq. 4 uses the antialiased A of Eq. 1); needs rres == eres
    std::vector<double> acc;
    std::vector<uint16_t> cnt;
    std::vector<double> val, tgt;
    std::vector<uint8_t> mask;
    int s2;

    double pix_err(double v, double t) const { double d = v - t; return l1 ? std::abs(d) : d * d; }

    // error change if edge e is added (dir=+1) or removed (dir=-1)
    double delta(int e, int dir) const {
        if (aa) {
            double d = 0;
            wu(EDGES[e], rres, [&](int q, double w) {
                if (!mask[q]) return;
                double a0 = std::min(acc[q], 1.0), a1 = std::min(acc[q] + dir * w, 1.0);
                d += pix_err(a1, tgt[q]) - pix_err(a0, tgt[q]);
            });
            return d;
        }
        int s = rres / eres;
        double dsum = 0; int cur = -1, k = 0;
        auto flush = [&]() {
            if (cur >= 0 && k && mask[cur]) {
                double v = val[cur];
                dsum += pix_err(v + dir * double(k) / s2, tgt[cur]) - pix_err(v, tgt[cur]);
            }
        };
        bresenham(EDGES[e], rres, [&](int q) {
            int lo = ((q / rres) / s) * eres + (q % rres) / s;
            if (lo != cur) { flush(); cur = lo; k = 0; }
            if (clamp) { if (dir > 0 ? cnt[q] == 0 : cnt[q] == 1) ++k; } else ++k;
        });
        flush();
        return dsum;
    }
    void apply(int e, int dir) {
        if (aa) { wu(EDGES[e], rres, [&](int q, double w) { acc[q] += dir * w; }); return; }
        int s = rres / eres;
        bresenham(EDGES[e], rres, [&](int q) {
            int lo = ((q / rres) / s) * eres + (q % rres) / s;
            bool change = clamp ? (dir > 0 ? cnt[q] == 0 : cnt[q] == 1) : true;
            cnt[q] += dir;
            if (change) val[lo] += dir * 1.0 / s2;
        });
    }

    std::vector<uint8_t> run(int& rounds) {
        size_t n = EDGES.size();
        std::vector<uint8_t> on(n, 0);
        cnt.assign(size_t(rres) * rres, 0);
        acc.assign(size_t(rres) * rres, 0.0);
        val.assign(size_t(eres) * eres, 0.0);
        s2 = (rres / eres) * (rres / eres);
        rounds = 0;
        bool changed = true;
        while (changed && rounds < 30) {
            changed = false; ++rounds;
            // addition stage: lazy greedy (gains only shrink as strings are added)
            std::vector<double> g(n);
            #pragma omp parallel for schedule(dynamic, 256)
            for (long e = 0; e < long(n); ++e) g[e] = on[e] ? 1e300 : delta(int(e), +1);
            std::priority_queue<std::pair<double, int>> pq;  // max of improvement
            for (size_t e = 0; e < n; ++e) if (!on[e] && g[e] < 0) pq.push({-g[e], int(e)});
            while (!pq.empty()) {
                auto [imp, e] = pq.top(); pq.pop();
                double d = delta(e, +1);
                if (d >= 0) continue;
                if (!pq.empty() && -d < pq.top().first) { pq.push({-d, e}); continue; }
                apply(e, +1); on[e] = 1; changed = true;
            }
            // removal stage
            bool rem = true;
            while (rem) {
                rem = false;
                for (size_t e = 0; e < n; ++e)
                    if (on[e] && delta(int(e), -1) < 0) { apply(int(e), -1); on[e] = 0; rem = true; changed = true; }
            }
            if (rounds > 1 && !changed) break;
        }
        return on;
    }
};

static std::vector<double> render_binary(const std::vector<uint8_t>& on, int res, bool clamp, bool aa) {
    std::vector<double> hi(size_t(res) * res, 0.0);
    for (size_t e = 0; e < EDGES.size(); ++e) {
        if (!on[e]) continue;
        if (aa) wu(EDGES[e], res, [&](int i, double w) { hi[i] += w; });
        else bresenham(EDGES[e], res, [&](int i) { hi[i] += 1; });
    }
    if (clamp) for (double& v : hi) v = std::min(v, 1.0);
    return res == LO ? hi : down(hi, res);
}

// Euler step input: with STRINGS_OUT set, write the indices of the chosen strings
static void dump_strings(const std::vector<uint8_t>& on) {
    const char* p = std::getenv("STRINGS_OUT");
    if (!p) return;
    FILE* f = fopen(p, "w");
    for (size_t i = 0; i < on.size(); ++i) if (on[i]) fprintf(f, "%zu\n", i);
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: birsak <in.png> <method> <out.png>\n"); return 1; }
    std::string m = argv[2];
    auto t0 = std::chrono::steady_clock::now();
    if (m == "prep4096") {
        // matched track input: same bilinear U as Eq. 5, circle kept, outside transparent
        auto y = load_ink(argv[1]);
        auto u = upsample(y, Z);
        auto mh = circle_mask(Z);
        std::vector<unsigned char> px(size_t(Z) * Z * 4);
        for (size_t i = 0; i < size_t(Z) * Z; ++i) {
            unsigned char g = (unsigned char)std::lround(255.0 * (1.0 - std::clamp(u[i], 0.0, 1.0)));
            px[i * 4] = px[i * 4 + 1] = px[i * 4 + 2] = g;
            px[i * 4 + 3] = mh[i] ? 255 : 0;
        }
        stbi_write_png(argv[3], Z, Z, 4, px.data(), Z * 4);
        return 0;
    }
    if (m == "render") {
        // shared renderer: thread list (N, 8) int32 npy in 4096 px -> D C(Ãx) at 512
        FILE* f = fopen(argv[1], "rb");
        if (!f) { fprintf(stderr, "cannot open npy\n"); return 1; }
        unsigned char pre[10];
        if (fread(pre, 1, 10, f) != 10) return 1;
        int hlen = pre[8] | (pre[9] << 8);
        fseek(f, 10 + hlen, SEEK_SET);
        int32_t row[8];
        std::vector<double> hi(size_t(Z) * Z, 0.0);
        long cnt = 0;
        auto mh = circle_mask(Z);  // threads outside the canvas circle do not count
        while (fread(row, sizeof(row), 1, f) == 1) {
            Seg s{row[4] + 0.5, row[5] + 0.5, row[6] + 0.5, row[7] + 0.5};
            bresenham(s, Z, [&](int i) { if (mh[i]) hi[i] = 1.0; });
            ++cnt;
        }
        fclose(f);
        save_ink(argv[3], down(hi, Z));
        printf("{\"strings\": %ld}\n", cnt);
        return 0;
    }
    build_edges();
    if (m == "render_strings") {
        // pin fork output (one string index per line) drawn exactly like Eq. 8 results
        std::vector<uint8_t> on(EDGES.size(), 0);
        FILE* f = fopen(argv[1], "r");
        if (!f) { fprintf(stderr, "cannot open strings\n"); return 1; }
        long e, n = 0;
        while (fscanf(f, "%ld", &e) == 1) { if (e >= 0 && e < long(EDGES.size()) && !on[e]) { on[e] = 1; ++n; } }
        fclose(f);
        save_ink(argv[3], render_binary(on, Z, true, false));
        printf("{\"strings\": %ld}\n", n);
        return 0;
    }
    if (m == "pinproject" || m == "pinproject_color") {
        // pinproject_color: same snapping for native thread lists (512 px coordinates),
        // but each string keeps its own grey and opacity and is composited in order at
        // 512 px, the way the native renderer draws threads.
        const bool colour = (m == "pinproject_color");
        const double sc = colour ? double(Z) / LO : 1.0;
        std::vector<long> order_e; std::vector<double> order_l, order_a;
        // fork 3: extend each thread to the pin circle, snap both ends to the nearest of
        // the 256 pins, and pick the closest of the 4 tangent strings of that pin pair.
        FILE* f = fopen(argv[1], "rb");
        if (!f) { fprintf(stderr, "cannot open npy\n"); return 1; }
        unsigned char pre[10];
        if (fread(pre, 1, 10, f) != 10) return 1;
        int hlen = pre[8] | (pre[9] << 8);
        fseek(f, 10 + hlen, SEEK_SET);
        double c = Z / 2.0, R = Z / 2.0 - 8.0;
        std::vector<uint8_t> on(EDGES.size(), 0);
        auto pair_base = [&](int i, int j) {  // index of the first of the 4 strings for i < j
            long b = 0;
            for (int k = 0; k < i; ++k) b += P - 1 - k;
            return 4 * (b + (j - i - 1));
        };
        int32_t row[8];
        long in = 0, kept = 0;
        while (fread(row, sizeof(row), 1, f) == 1) {
            ++in;
            double x1 = (row[4] + 0.5) * sc, y1 = (row[5] + 0.5) * sc, x2 = (row[6] + 0.5) * sc, y2 = (row[7] + 0.5) * sc;
            double dx = x2 - x1, dy = y2 - y1, L = std::hypot(dx, dy);
            if (L < 1e-9) continue;
            dx /= L; dy /= L;
            // solve |p + t d - c|^2 = R^2
            double ox = x1 - c, oy = y1 - c;
            double b = ox * dx + oy * dy, cc = ox * ox + oy * oy - R * R, disc = b * b - cc;
            if (disc <= 0) continue;
            double s = std::sqrt(disc), t1 = -b - s, t2 = -b + s;
            auto pin_of = [&](double t) {
                double a = std::atan2(y1 + t * dy - c, x1 + t * dx - c);
                if (a < 0) a += 2 * M_PI;
                return int(std::lround(a / (2 * M_PI) * P)) % P;
            };
            int i = pin_of(t1), j = pin_of(t2);
            if (i == j) continue;
            if (i > j) std::swap(i, j);
            long base = pair_base(i, j);
            double mx = (x1 + x2) / 2, my = (y1 + y2) / 2, best = 1e300; long be = base;
            for (int k = 0; k < 4; ++k) {
                const Seg& e = EDGES[base + k];
                double ex = e.x2 - e.x1, ey = e.y2 - e.y1, el = std::hypot(ex, ey);
                double dist = std::abs((mx - e.x1) * ey - (my - e.y1) * ex) / el;
                if (dist < best) { best = dist; be = base + k; }
            }
            if (!on[be]) ++kept;
            on[be] = 1;
            if (colour) {
                order_e.push_back(be);
                order_l.push_back((0.299 * row[0] + 0.587 * row[1] + 0.114 * row[2]) / 255.0);
                order_a.push_back(row[3] / 255.0);
            }
        }
        fclose(f);
        std::vector<double> out;
        if (colour) {
            std::vector<double> g(size_t(LO) * LO, 1.0);  // white canvas, grey value
            for (size_t k = 0; k < order_e.size(); ++k) {
                double a = order_a[k], l = order_l[k];
                bresenham(EDGES[order_e[k]], LO, [&](int i) { g[i] = g[i] * (1 - a) + l * a; });
            }
            out.resize(g.size());
            for (size_t i = 0; i < g.size(); ++i) out[i] = 1.0 - g[i];
        } else {
            out = render_binary(on, Z, true, false);
            dump_strings(on);
        }
        save_ink(argv[3], out);
        printf("{\"threads_in\": %ld, \"strings\": %ld}\n", in, kept);
        return 0;
    }
    auto y = load_ink(argv[1]);
    auto mlo = circle_mask(LO);
    for (int i = 0; i < LO * LO; ++i) if (!mlo[i]) y[i] = 0;
    std::vector<double> out;
    long strings = 0; int rounds = 0;

    if (m == "eq1" || m == "eq1r") {
        LinOp op{LO, true, &mlo};
        auto x = lsqr(op, y, 200);
        if (m == "eq1") { op.A(x, out); strings = long(EDGES.size()); }
        else { auto b = round_binary(x); out = render_binary(b, LO, true, true);
               for (auto v : b) strings += v; }
    } else if (m == "eq3" || m == "eq3r") {
        auto mhi = circle_mask(Z);
        auto uy = upsample(y, Z);
        for (size_t i = 0; i < uy.size(); ++i) if (!mhi[i]) uy[i] = 0;
        LinOp op{Z, false, &mhi};
        auto x = lsqr(op, uy, 100);
        if (m == "eq3") { std::vector<double> hi; op.A(x, hi); out = down(hi, Z); strings = long(EDGES.size()); }
        else { auto b = round_binary(x); out = render_binary(b, Z, true, false);
               for (auto v : b) strings += v; }
    } else if (m == "eq4" || m == "eq5" || m == "eq7" || m == "eq8") {
        Greedy g;
        if (m == "eq4") { g.rres = LO; g.eres = LO; g.clamp = true;  g.l1 = false; g.aa = true; g.tgt = y; g.mask = mlo; }
        if (m == "eq5") { g.rres = Z;  g.eres = Z;  g.clamp = true;  g.l1 = false; g.mask = circle_mask(Z);
                          g.tgt = upsample(y, Z); }
        if (m == "eq7") { g.rres = Z;  g.eres = LO; g.clamp = false; g.l1 = true;  g.tgt = y; g.mask = mlo; }
        if (m == "eq8") { g.rres = Z;  g.eres = LO; g.clamp = true;  g.l1 = false; g.tgt = y; g.mask = mlo; }
        auto on = g.run(rounds);
        dump_strings(on);
        for (auto v : on) strings += v;
        // show each result the way the paper's model sees it (Fig. 3)
        if (m == "eq4") out = render_binary(on, LO, true, true);
        else if (m == "eq5") out = render_binary(on, Z, true, false);
        else if (m == "eq7") out = render_binary(on, Z, false, false);
        else out = render_binary(on, Z, true, false);
    } else { fprintf(stderr, "unknown method\n"); return 1; }

    save_ink(argv[3], out);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("{\"method\": \"%s\", \"strings\": %ld, \"rounds\": %d, \"seconds\": %.1f}\n", m.c_str(), strings, rounds, secs);
    return 0;
}
