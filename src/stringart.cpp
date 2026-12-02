// StringArt launcher: reproduce the paper's results from a menu (or from the command line).
//
// Pick a set of images and a method. Each picture is run with the unchanged program of the
// version tested in the paper (src/algorithms/, src/eq1_*.cpp), rendered exactly as the paper
// does, scored (RMS error and SSIM inside the circle, against the 512 x 512 input) and compared
// with the paper's own run of the same picture (reference/*.csv). Results go to
// results/<images>/<method>/: results.csv and, per picture, picture.png, strings.txt and log.txt.
// Pictures already finished are reused, so a stopped run can be started again.
//
// Command line (no menu):  stringart --images heldout|quick|design --method A64|A63|A13|A137|A108|Eq1|Eq1_marks|table1
//                          [--jobs N] [--yes]        and  stringart --help
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace fs = std::filesystem;

#ifdef _WIN32
static const std::string EXE = ".exe";
#else
static const std::string EXE = "";
#endif

// ---------------------------------------------------------------- what can be run
struct Method {
    std::string key, program, role;
    bool greedy;  // the greedy method and its exact variant run until a round changes nothing
};
static const std::vector<Method> METHODS = {
    {"A64", "a64_lowest_error", "lowest error", false},
    {"A63", "a63_best_tradeoff", "best balance", false},
    {"A13", "a13_same_work", "lowest error with no more work than the greedy method", false},
    {"A137", "a137_five_times_fewer", "lowest error with at least 5x less work", false},
    {"A108", "a108_ten_times_fewer", "lowest error with at least 10x less work", false},
    {"Eq1", "eq1_baseline", "the greedy method of Birsak et al. (the baseline)", true},
    {"Eq1_marks", "eq1_marks", "greedy method with change marks: same result, less work", true},
};
static const Method* find_method(const std::string& k) {
    for (auto& m : METHODS) if (m.key == k) return &m;
    return nullptr;
}

struct ImageSet {
    std::string key, title, folder, reference, note;
    std::vector<std::string> images;
};

// ---------------------------------------------------------------- metrics (as the paper's run_compare.py)
static const int S = 512;
static std::vector<double> grey(const fs::path& p) {
    int w, h, c;
    unsigned char* d = stbi_load(p.string().c_str(), &w, &h, &c, 1);
    if (!d || w != S || h != S) {
        if (d) stbi_image_free(d);
        return {};
    }
    std::vector<double> g(S * S);
    for (int i = 0; i < S * S; ++i) g[i] = d[i] / 255.0;
    stbi_image_free(d);
    return g;
}
static bool in_circle(int y, int x) {
    double c = (S - 1) / 2.0, r = S / 2.0;
    return (x - c) * (x - c) + (y - c) * (y - c) <= r * r;
}
static double rms(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0; long n = 0;
    for (int y = 0; y < S; ++y)
        for (int x = 0; x < S; ++x)
            if (in_circle(y, x)) { double d = a[y * S + x] - b[y * S + x]; s += d * d; ++n; }
    return std::sqrt(s / n);
}
// Gaussian filter, sigma 1.5, radius 5, reflect padding (numpy "reflect"), rows then columns
static std::vector<double> gauss(const std::vector<double>& img) {
    const int r = 5;
    double k[2 * r + 1], ks = 0;
    for (int i = -r; i <= r; ++i) { k[i + r] = std::exp(-0.5 * (i / 1.5) * (i / 1.5)); ks += k[i + r]; }
    for (double& v : k) v /= ks;
    auto refl = [](int i) { if (i < 0) return -i; if (i >= S) return 2 * (S - 1) - i; return i; };
    std::vector<double> t((S + 2 * r) * S), out(S * S);
    for (int yy = 0; yy < S + 2 * r; ++yy) {
        int y = refl(yy - r);
        for (int x = 0; x < S; ++x) {
            double s = 0;
            for (int i = 0; i <= 2 * r; ++i) s += k[i] * img[y * S + refl(x + i - r)];
            t[yy * S + x] = s;
        }
    }
    for (int y = 0; y < S; ++y)
        for (int x = 0; x < S; ++x) {
            double s = 0;
            for (int i = 0; i <= 2 * r; ++i) s += k[i] * t[(y + i) * S + x];
            out[y * S + x] = s;
        }
    return out;
}
static double ssim(std::vector<double> a, const std::vector<double>& b) {
    for (int y = 0; y < S; ++y)
        for (int x = 0; x < S; ++x)
            if (!in_circle(y, x)) a[y * S + x] = b[y * S + x];  // same surround at the rim
    const double c1 = 0.01 * 0.01, c2 = 0.03 * 0.03;
    std::vector<double> aa(S * S), bb(S * S), ab(S * S);
    for (int i = 0; i < S * S; ++i) { aa[i] = a[i] * a[i]; bb[i] = b[i] * b[i]; ab[i] = a[i] * b[i]; }
    auto ma = gauss(a), mb = gauss(b), saa = gauss(aa), sbb = gauss(bb), sab = gauss(ab);
    double s = 0; long n = 0;
    for (int y = 0; y < S; ++y)
        for (int x = 0; x < S; ++x) {
            if (!in_circle(y, x)) continue;
            int i = y * S + x;
            double va = saa[i] - ma[i] * ma[i], vb = sbb[i] - mb[i] * mb[i], cv = sab[i] - ma[i] * mb[i];
            s += ((2 * ma[i] * mb[i] + c1) * (2 * cv + c2)) / ((ma[i] * ma[i] + mb[i] * mb[i] + c1) * (va + vb + c2));
            ++n;
        }
    return s / n;
}

// ---------------------------------------------------------------- helpers
static int run(const std::string& cmd) {
#ifdef _WIN32
    return std::system(("\"" + cmd + "\"").c_str());  // cmd.exe needs the whole line quoted
#else
    return std::system(cmd.c_str());
#endif
}
static std::string q(const fs::path& p) { return "\"" + p.string() + "\""; }
static std::string last_json(const fs::path& p) {
    std::ifstream f(p);
    std::string l, last;
    while (std::getline(f, l)) if (!l.empty() && l[0] == '{') last = l;
    return last;
}
static std::string json_field(const std::string& j, const std::string& key) {
    auto p = j.find("\"" + key + "\"");
    if (p == std::string::npos) return "";
    p = j.find(':', p);
    auto e = j.find_first_of(",}", p);
    std::string v = j.substr(p + 1, e - p - 1);
    v.erase(0, v.find_first_not_of(" \""));
    v.erase(v.find_last_not_of(" \"") + 1);
    return v;
}
static std::vector<std::string> split(const std::string& l) {
    std::vector<std::string> c; std::stringstream ss(l); std::string x;
    while (std::getline(ss, x, ',')) c.push_back(x);
    return c;
}
static double num(const std::string& s) { return s.empty() ? NAN : std::atof(s.c_str()); }
static std::string mins(double sec) {
    char b[64];
    if (sec < 90) std::snprintf(b, sizeof b, "under 2 minutes");
    else if (sec < 5400) std::snprintf(b, sizeof b, "about %.0f minutes", sec / 60);
    else std::snprintf(b, sizeof b, "about %.1f hours", sec / 3600);
    return b;
}
static std::string pct(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%+.2f%%", std::fabs(v) < 0.005 ? 0.0 : v);
    return std::string(b) == "+0.00%" ? "0.00%" : b;
}
static std::string times(double v) { char b[32]; std::snprintf(b, sizeof b, v < 10 ? "%.2fx" : "%.1fx", v); return b; }

// the paper's per-picture values: (method, image) -> row
struct Ref { double strings = NAN, checks = NAN, rms = NAN, ssim = NAN, cpu = NAN; };
using RefMap = std::map<std::pair<std::string, std::string>, Ref>;
static RefMap load_ref(const fs::path& p) {
    RefMap m;
    std::ifstream f(p);
    std::string l;
    std::getline(f, l);  // algorithm,image,strings,error_checks,rms,ssim,cpu_seconds
    while (std::getline(f, l)) {
        auto c = split(l);
        if (c.size() >= 6) m[{c[0], c[1]}] = {num(c[2]), num(c[3]), num(c[4]), num(c[5]), c.size() > 6 ? num(c[6]) : NAN};
    }
    return m;
}

struct Row {
    std::string image;
    double strings = NAN, checks = NAN, seconds = NAN, rms = NAN, ssim = NAN;
    bool ok = false, reused = false;
};

// ---------------------------------------------------------------- one method on one set of images
static unsigned g_jobs = 0;

static bool run_method(const Method& M, const ImageSet& I, const fs::path& root, const fs::path& bin, bool ask) {
    RefMap ref = load_ref(root / "reference" / I.reference);
    fs::path prog = bin / (M.program + EXE), renderer = bin / ("eq1_birsak" + EXE);
    for (auto& p : {prog, renderer})
        if (!fs::exists(p)) {
            std::printf("\n  Cannot find the program %s.\n  Build the programs first: on Linux run  sh build/build_linux.sh  (needs g++ 13 or newer);\n"
                        "  on Windows the programs come with the repository (windows\\), so download it again.\n", p.string().c_str());
            return false;
        }
    unsigned jobs = g_jobs ? g_jobs : std::max(1u, std::thread::hardware_concurrency());
    jobs = std::min<unsigned>(jobs, I.images.size());
    fs::path outdir = root / "results" / I.key / M.key;
    // time estimate from the CPU time of the paper's runs, for the pictures not done yet
    double cpu = 0; int todo = 0;
    for (auto& im : I.images)
        if (!fs::exists(outdir / im / "result.txt")) {
            ++todo;
            auto it = ref.find({M.key, im});
            cpu += (it != ref.end() && !std::isnan(it->second.cpu)) ? it->second.cpu : 60;
        }
    double eta = cpu / jobs * 1.15;
    std::printf("\n%s (%s) on %zu %s\n", M.key.c_str(), M.role.c_str(), I.images.size(), I.title.c_str());
    if (todo < int(I.images.size())) std::printf("  %zu already done (reused), %d to run\n", I.images.size() - todo, todo);
    if (todo) std::printf("  %d at a time on this computer: expected %s\n", jobs, mins(eta).c_str());
    if (ask && todo && eta > 600) {
        std::printf("  Start? [Y/n] ");
        std::fflush(stdout);
        std::string s;
        if (!std::getline(std::cin, s)) return false;
        if (!s.empty() && (s[0] == 'n' || s[0] == 'N')) { std::printf("  Not started.\n"); return false; }
    }
    if (todo) std::printf("  (you can stop with Ctrl+C at any time; finished pictures are kept)\n\n");

    std::vector<Row> rows(I.images.size());
    std::atomic<int> next{0}, done{0};
    std::mutex io;
    auto t0 = std::chrono::steady_clock::now();
    auto worker = [&]() {
        for (int k; (k = next++) < int(I.images.size());) {
            const std::string& im = I.images[k];
            fs::path d = outdir / im, input = root / I.folder / (im + ".png"), png = d / "picture.png", log = d / "log.txt",
                     res = d / "result.txt";
            Row& R = rows[k];
            R.image = im;
            if (fs::exists(res)) {  // finished earlier: reuse
                std::ifstream f(res);
                f >> R.strings >> R.checks >> R.seconds >> R.rms >> R.ssim;
                R.ok = R.reused = true;
            } else {
                fs::create_directories(d);
                std::string extra = M.greedy ? " --rounds 100000" : " --threads 128000 --seed 8";
                int rc = run(q(prog) + " " + q(input) + " --out " + q(d) + extra + " > " + q(log) + " 2>&1");
                if (rc == 0)
                    rc = run(q(renderer) + " " + q(d / "strings.txt") + " render_strings " + q(png) + " > " + q(d / "render_log.txt") + " 2>&1");
                std::string j = last_json(log);
                R.strings = num(json_field(j, "strings"));
                R.checks = num(json_field(j, "lines"));
                R.seconds = num(json_field(j, "seconds"));
                auto z = grey(png), y = grey(input);
                if (rc == 0 && !z.empty() && !y.empty()) {
                    R.rms = rms(z, y);
                    R.ssim = ssim(z, y);
                    R.ok = true;
                    std::ofstream f(res);
                    f.precision(17);
                    f << R.strings << " " << R.checks << " " << R.seconds << " " << R.rms << " " << R.ssim << "\n";
                }
            }
            std::lock_guard<std::mutex> g(io);
            int n = ++done;
            auto it = ref.find({M.key, im});
            bool match = R.ok && it != ref.end() && std::fabs(R.rms - it->second.rms) < 1e-9;
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::string left = (n < int(I.images.size()) && el > 5) ? ", " + mins(el / n * (I.images.size() - n)) + " left" : "";
            if (R.ok)
                std::printf("  [%2d/%zu] %-14s RMS %.6f  %s%s%s\n", n, I.images.size(), im.c_str(), R.rms,
                            it == ref.end() ? "" : (match ? "same as the paper" : "DIFFERENT from the paper"),
                            R.reused ? " (reused)" : "", left.c_str());
            else
                std::printf("  [%2d/%zu] %-14s FAILED: see %s%s\n", n, I.images.size(), im.c_str(), log.string().c_str(), left.c_str());
            std::fflush(stdout);
        }
    };
    std::vector<std::thread> ts;
    for (unsigned i = 0; i < jobs; ++i) ts.emplace_back(worker);
    for (auto& t : ts) t.join();

    // results.csv and the summary, next to the paper's values on the same pictures
    fs::path csv = outdir / "results.csv";
    std::ofstream f(csv);
    f << "image,method,strings,error_checks,seconds,rms,ssim,paper_rms,same_as_paper,eq1_rms,change_vs_eq1_pct\n";
    int n = 0, nok = 0, nmatch = 0, nref = 0, wins = 0, pwins = 0;
    double ch = 0, pch = 0, chk = 0, pchk = 0, e1chk = 0;
    for (auto& R : rows) {
        auto p = ref.count({M.key, R.image}) ? ref[{M.key, R.image}] : Ref{};
        auto e = ref.count({"Eq1", R.image}) ? ref[{"Eq1", R.image}] : Ref{};
        bool match = R.ok && !std::isnan(p.rms) && std::fabs(R.rms - p.rms) < 1e-9;
        // differences below 1e-9 are rounding between this program and the paper's Python scoring
        double c = R.ok && !std::isnan(e.rms) ? (std::fabs(R.rms - e.rms) < 1e-9 ? 0.0 : 100.0 * (R.rms - e.rms) / e.rms) : NAN;
        char b[640];
        std::snprintf(b, sizeof b, "%s,%s,%.0f,%.0f,%.2f,%.10f,%.10f,%s,%s,%.10f,%s\n", R.image.c_str(), M.key.c_str(), R.strings, R.checks,
                      R.seconds, R.rms, R.ssim, std::isnan(p.rms) ? "" : std::to_string(p.rms).c_str(),
                      std::isnan(p.rms) ? "" : (match ? "yes" : "no"), e.rms, std::isnan(c) ? "" : std::to_string(c).c_str());
        f << b;
        ++n;
        if (!R.ok) continue;
        ++nok;
        if (!std::isnan(c)) { ch += c; wins += c < 0; chk += R.checks; e1chk += e.checks; }
        if (!std::isnan(p.rms) && !std::isnan(e.rms)) {
            ++nref; nmatch += match; pch += 100.0 * (p.rms - e.rms) / e.rms; pwins += p.rms < e.rms; pchk += p.checks;
        }
    }
    f.close();
    std::printf("\n  Summary: %s on %d of %d %s finished\n", M.key.c_str(), nok, n, I.title.c_str());
    if (nok && e1chk > 0) {
        std::printf("    change in error against greedy:   %-9s", pct(ch / nok).c_str());
        if (nref == nok) std::printf(" (paper: %s)", pct(pch / nref).c_str());
        std::printf("\n    less error than greedy on:       %d of %d images", wins, nok);
        if (nref == nok) std::printf(" (paper: %d)", pwins);
        std::printf("\n    work (checks) against greedy:     %-7s", times(chk / e1chk).c_str());
        if (nref == nok) std::printf(" (paper: %s)", times(pchk / e1chk).c_str());
        std::printf("\n");
    }
    if (nref) std::printf("    identical to the paper's run:     %d of %d images%s\n", nmatch, nref,
                          nmatch == nref ? "" : "  (see results.csv; a different compiler can change the last digits)");
    if (nok < n) std::printf("    %d pictures failed; each has a log.txt in its folder explaining why.\n", n - nok);
    std::printf("  Files: %s\n", outdir.string().c_str());
    return nok == n;
}

// ---------------------------------------------------------------- image sets
static std::vector<std::string> list_pngs(const fs::path& d) {
    std::vector<std::string> v;
    if (fs::exists(d))
        for (auto& e : fs::directory_iterator(d))
            if (e.path().extension() == ".png") v.push_back(e.path().stem().string());
    std::sort(v.begin(), v.end());
    return v;
}
static std::vector<ImageSet> image_sets(const fs::path& root) {
    auto held = list_pngs(root / "images" / "heldout");
    // the quick check: the first four images of the paper's random draw (seed 2027)
    std::vector<std::string> quick = {"000000245448", "000000294163", "000000070254", "000000255749"};
    std::vector<std::string> design = {"marie_curie", "alan_turing", "albert_einstein", "nelson_mandela", "mahatma_gandhi",
                                       "puppy", "popeye", "peace"};
    return {{"heldout", "held-out images (the paper's results)", "images/heldout", "heldout_results.csv",
             "the 40 COCO images every number in the paper comes from", held},
            {"quick", "held-out images (quick check)", "images/heldout", "heldout_results.csv",
             "4 of the 40, to check the programs in a few minutes", quick},
            {"design", "design images (not reported in the paper)", "images/design", "design_results.csv",
             "the 8 images the algorithms were developed on", design}};
}

static void help() {
    std::printf(
        "\nStringArt: reproduce the results of the paper\n"
        "  'Pair Gains for Escaping One-Flip Greedy Optima in Binary Least Squares'\n\n"
        "Choose a set of images, then a method. Every picture is run, drawn, scored and compared\n"
        "with the paper's own run of the same picture. Results go to results/<images>/<method>/.\n\n"
        "Methods: A64, A63, A13, A137 and A108 are the paper's five algorithms. Eq1 ('Greedy') is the\n"
        "greedy method of Birsak et al. they are compared with, and 'table1' runs all seven.\n"
        "'Change in error' is the percentage against the greedy method on the same image: minus = less error.\n"
        "'Work' is the number of checks (gain evaluations) against the greedy method.\n\n"
        "Command line: stringart --images heldout|quick|design --method A64|A63|A13|A137|A108|Eq1|Eq1_marks|table1\n"
        "              [--jobs N] [--yes]\n"
        "More in README.md.\n");
}

static std::string prompt(const std::string& p) {
    std::printf("%s", p.c_str());
    std::fflush(stdout);
    std::string s;
    if (!std::getline(std::cin, s)) return "0";
    return s;
}

int main(int argc, char** argv) {
    fs::path bin = fs::weakly_canonical(fs::absolute(fs::path(argv[0]))).parent_path();
    fs::path root = bin.parent_path();  // the launcher sits in linux/ or windows/
    if (!fs::exists(root / "images")) root = fs::current_path();
#ifdef _WIN32
    _putenv("OMP_NUM_THREADS=1");
#else
    setenv("OMP_NUM_THREADS", "1", 1);  // one core per picture; the pictures run side by side
#endif
    auto sets = image_sets(root);
    std::vector<std::string> table1 = {"Eq1", "Eq1_marks", "A64", "A63", "A13", "A137", "A108"};

    // command line
    std::string a_img, a_meth;
    bool yes = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--help" || a == "-h") { help(); return 0; }
        else if (a == "--images" && i + 1 < argc) a_img = argv[++i];
        else if (a == "--method" && i + 1 < argc) a_meth = argv[++i];
        else if (a == "--jobs" && i + 1 < argc) g_jobs = std::max(1, std::atoi(argv[++i]));
        else if (a == "--yes") yes = true;
        else { std::printf("Unknown option '%s'.\n", a.c_str()); help(); return 2; }
    }
    if (!a_img.empty() || !a_meth.empty()) {
        auto si = std::find_if(sets.begin(), sets.end(), [&](const ImageSet& s) { return s.key == a_img; });
        if (si == sets.end()) { std::printf("--images must be heldout, quick or design.\n"); return 2; }
        std::vector<std::string> ms = a_meth == "table1" ? table1 : std::vector<std::string>{a_meth};
        bool ok = true;
        for (auto& k : ms) {
            auto m = find_method(k);
            if (!m) { std::printf("--method must be one of A64 A63 A13 A137 A108 Eq1 Eq1_marks table1.\n"); return 2; }
            ok = run_method(*m, *si, root, bin, !yes) && ok;
        }
        return ok ? 0 : 1;
    }

    // menu
    std::printf("\n=== StringArt: reproduce the paper's results ===\n"
                "Pick images, then a method; each run is checked against the paper's run of the same picture.\n");
    for (;;) {
        std::printf("\nImages:\n");
        for (size_t i = 0; i < sets.size(); ++i)
            std::printf("  %zu) %-44s %zu images: %s\n", i + 1, sets[i].title.c_str(), sets[i].images.size(), sets[i].note.c_str());
        std::printf("  h) help    0) exit\n");
        std::string s = prompt("Choice: ");
        if (s == "0" || s == "q") return 0;
        if (s == "h") { help(); continue; }
        int c = std::atoi(s.c_str());
        if (c < 1 || c > int(sets.size())) { std::printf("Please type 1, 2, 3, h or 0.\n"); continue; }
        const ImageSet& I = sets[c - 1];
        if (I.images.empty()) { std::printf("No images found in %s.\n", (root / I.folder).string().c_str()); continue; }
        for (;;) {
            RefMap ref = load_ref(root / "reference" / I.reference);
            std::printf("\nMethod (on %s; paper's change in error and work against the greedy method):\n", I.title.c_str());
            for (size_t i = 0; i < METHODS.size(); ++i) {
                const auto& M = METHODS[i];
                double ch = 0, chk = 0, e1 = 0; int nn = 0;
                for (auto& im : I.images) {
                    auto p = ref.find({M.key, im}), e = ref.find({"Eq1", im});
                    if (p == ref.end() || e == ref.end()) continue;
                    ch += 100.0 * (p->second.rms - e->second.rms) / e->second.rms; chk += p->second.checks; e1 += e->second.checks; ++nn;
                }
                std::string paper = nn ? pct(ch / nn) + " error, " + times(chk / e1) + " work" : "";
                std::printf("  %zu) %-10s %-48s %s\n", i + 1, M.key == "Eq1" ? "Greedy" : M.key == "Eq1_marks" ? "Greedy+m" : M.key.c_str(),
                            M.role.c_str(), paper.c_str());
            }
            std::printf("  8) all seven, one after another\n  b) back    0) exit\n");
            s = prompt("Choice: ");
            if (s == "0" || s == "q") return 0;
            if (s == "b") break;
            c = std::atoi(s.c_str());
            if (c >= 1 && c <= int(METHODS.size())) run_method(METHODS[c - 1], I, root, bin, true);
            else if (c == 8) for (auto& k : table1) run_method(*find_method(k), I, root, bin, true);
            else { std::printf("Please type a number from the list, b or 0.\n"); continue; }
            prompt("\nPress Enter to return to the menu.");
        }
    }
}
