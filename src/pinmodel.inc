// ----------------------------------------------------------------------------
// Pin fork (Birsak et al. rules). Every algorithm works on the 512 px input and
// draws only pin strings: 256 pins, 4 tangent strings per pin pair (pin 13 px wide
// on the 4096 px string grid), black opaque 0.15 mm thread (1 px at 4096), each
// string at most once. All share their picture model and error (Eq. 8):
// strings drawn at 4096 with Bresenham, clamped (opaque), box-filtered to 512,
// squared error to the 512 px target inside the circle. Same code as birsak.cpp.
// ----------------------------------------------------------------------------
namespace pm {
static const int P = 256, Z = 4096, LO = 512;
static const double PIN_R = 6.5;
struct Seg { double x1, y1, x2, y2; };
static std::vector<Seg> EDGES;
static std::vector<uint8_t> cnt;     // 4096^2 coverage (0/1 after clamp)
static std::vector<double> val, tgt; // 512^2 rendered ink and target ink
static std::vector<uint8_t> mask, on;
static bool active = false;

static void build_edges() {
    double c = Z / 2.0, R = Z / 2.0 - 8.0;
    std::vector<double> px(P), py(P);
    for (int k = 0; k < P; ++k) {
        double t = 2 * PI * k / P;
        px[k] = c + R * std::cos(t);
        py[k] = c + R * std::sin(t);
    }
    for (int i = 0; i < P; ++i)
        for (int j = i + 1; j < P; ++j) {
            double dx = px[j] - px[i], dy = py[j] - py[i], d = std::hypot(dx, dy);
            double ux = dx / d, uy = dy / d, nx = -uy, ny = ux;
            for (int sgn : {1, -1})
                EDGES.push_back({px[i] + sgn * PIN_R * nx, py[i] + sgn * PIN_R * ny,
                                 px[j] + sgn * PIN_R * nx, py[j] + sgn * PIN_R * ny});
            double phi = std::asin(std::min(1.0, 2 * PIN_R / d));
            for (int sgn : {1, -1}) {
                double a = sgn * phi;
                double vx = ux * std::cos(a) - uy * std::sin(a), vy = ux * std::sin(a) + uy * std::cos(a);
                double mx = -vy, my = vx;
                EDGES.push_back({px[i] + PIN_R * mx, py[i] + PIN_R * my, px[j] - PIN_R * mx, py[j] - PIN_R * my});
            }
        }
}

template <class F>
static void bresenham(const Seg& s, F f) {
    int x0 = int(std::floor(s.x1)), y0 = int(std::floor(s.y1));
    int x1 = int(std::floor(s.x2)), y1 = int(std::floor(s.y2));
    int dx = std::abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
    int dy = -std::abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
    int err = dx + dy;
    while (true) {
        if (x0 >= 0 && y0 >= 0 && x0 < Z && y0 < Z) f(y0 * Z + x0);
        if (x0 == x1 && y0 == y1) break;
        int e2 = 2 * err;
        if (e2 >= dy) { err += dy; x0 += sx; }
        if (e2 <= dx) { err += dx; y0 += sy; }
    }
}

static void init(const std::string& target_png) {
    int w, h, c;
    unsigned char* d = stbi_load(target_png.c_str(), &w, &h, &c, 1);
    if (!d || w != LO || h != LO) { std::cerr << "pins: need a 512x512 target\n"; std::exit(1); }
    tgt.assign(LO * LO, 0.0);
    mask.assign(LO * LO, 0);
    double cc = (LO - 1) / 2.0, r2 = (LO / 2.0) * (LO / 2.0);
    for (int y = 0; y < LO; ++y)
        for (int x = 0; x < LO; ++x) {
            int i = y * LO + x;
            mask[i] = ((x - cc) * (x - cc) + (y - cc) * (y - cc)) <= r2;
            tgt[i] = mask[i] ? 1.0 - d[i] / 255.0 : 0.0;
        }
    stbi_image_free(d);
    build_edges();
    cnt.assign(size_t(Z) * Z, 0);
    val.assign(LO * LO, 0.0);
    on.assign(EDGES.size(), 0);
    active = true;
}

// error change if string e is added (negative = picture gets closer)
static double delta(int e) {
    if (on[e]) return 1e300;
    const int s = Z / LO; const double s2 = s * s;
    double dsum = 0; int cur = -1, k = 0;
    auto flush = [&]() {
        if (cur >= 0 && k && mask[cur]) {
            double v = val[cur], t = tgt[cur], a = v + k / s2;
            dsum += (a - t) * (a - t) - (v - t) * (v - t);
        }
    };
    bresenham(EDGES[e], [&](int q) {
        int lo = ((q / Z) / s) * LO + (q % Z) / s;
        if (lo != cur) { flush(); cur = lo; k = 0; }
        if (cnt[q] == 0) ++k;
    });
    flush();
    return dsum;
}

static void apply(int e) {
    const int s = Z / LO; const double s2 = s * s;
    bresenham(EDGES[e], [&](int q) {
        int lo = ((q / Z) / s) * LO + (q % Z) / s;
        if (cnt[q] == 0) val[lo] += 1.0 / s2;
        cnt[q] = 1;
    });
    on[e] = 1;
}

static long pair_base(int i, int j) {  // first of the 4 strings of pins i < j
    long b = 0;
    for (int k = 0; k < i; ++k) b += P - 1 - k;
    return 4 * (b + (j - i - 1));
}

// snap a line given in 512 px coordinates to a pin string: extend it to the pin
// circle, take the nearest pin at each end, and the closest of the 4 tangent strings
static int snap(double x1, double y1, double x2, double y2) {
    const double sc = double(Z) / LO, c = Z / 2.0, R = Z / 2.0 - 8.0;
    x1 = (x1 + 0.5) * sc; y1 = (y1 + 0.5) * sc; x2 = (x2 + 0.5) * sc; y2 = (y2 + 0.5) * sc;
    double dx = x2 - x1, dy = y2 - y1, L = std::hypot(dx, dy);
    if (L < 1e-9) return -1;
    dx /= L; dy /= L;
    double ox = x1 - c, oy = y1 - c;
    double b = ox * dx + oy * dy, cc = ox * ox + oy * oy - R * R, disc = b * b - cc;
    if (disc <= 0) return -1;
    double sq = std::sqrt(disc), t1 = -b - sq, t2 = -b + sq;
    auto pin_of = [&](double t) {
        double a = std::atan2(y1 + t * dy - c, x1 + t * dx - c);
        if (a < 0) a += 2 * PI;
        return int(std::lround(a / (2 * PI) * P)) % P;
    };
    int i = pin_of(t1), j = pin_of(t2);
    if (i == j) return -1;
    if (i > j) std::swap(i, j);
    long base = pair_base(i, j);
    double mx = (x1 + x2) / 2, my = (y1 + y2) / 2, best = 1e300; long be = base;
    for (int k = 0; k < 4; ++k) {
        const Seg& e = EDGES[base + k];
        double ex = e.x2 - e.x1, ey = e.y2 - e.y1, el = std::hypot(ex, ey);
        double dist = std::abs((mx - e.x1) * ey - (my - e.y1) * ex) / el;
        if (dist < best) { best = dist; be = base + k; }
    }
    return int(be);
}

// string e in 512 px coordinates (for algorithms that keep line lists)
static void ends512(int e, float& x1, float& y1, float& x2, float& y2) {
    const double sc = double(LO) / Z;
    x1 = float(EDGES[e].x1 * sc - 0.5); y1 = float(EDGES[e].y1 * sc - 0.5);
    x2 = float(EDGES[e].x2 * sc - 0.5); y2 = float(EDGES[e].y2 * sc - 0.5);
}

// squared ink still missing at a 512 px pixel (strings only add ink)
static inline double need(int i) {
    double d = tgt[i] - val[i];
    return (mask[i] && d > 0) ? d * d : 0.0;
}
}  // namespace pm

