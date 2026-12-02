"""Numbers and the table of the quantisation section of the MathAI paper, from the held-out
runs only. Writes ../../paper_birsak/data/quant_numbers.tex and quant_tab.tex.

Analysis as pre-registered (docs/devlog.md, 2026-12-02): per layer, the change in E against
the one-flip optimum reached from GPTQ (flip-gptq), in percent, and the checks as a multiple
of flip-gptq's; mean over layers with a 95% bootstrap interval (10,000 resamples of the
layers), share of layers with less error, sign-flip test with 100,000 random sign patterns,
Holm over the four group methods per model.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import analyze as A

HERE = Path(__file__).resolve().parent
# where the LaTeX numbers and table go (the release sets QUANT_PAPER_DATA)
DATA = Path(os.environ.get("QUANT_PAPER_DATA", HERE.parent.parent / "paper_birsak" / "data"))
MODELS = [("opt-125m", "OPT", "OPT-125M"), ("qwen2.5-0.5b", "Qwen", "Qwen2.5-0.5B")]
PLAN = json.loads((HERE / "heldout_plan.json").read_text())
ROLES = PLAN["roles"]
LOW, KNEE = ROLES["lowest error"], ROLES["best balance"]
CORR, RAND = ROLES["control, linked by correlation"], ROLES["control, random"]
GROUPS = [LOW, KNEE, CORR, RAND]
FLIP_N = 100_000


def boot_ci(v, n=10000, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), size=(n, len(v)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def flip_p(v, n=FLIP_N, seed=0):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n, len(v)))
    null = np.abs((signs * v).mean(axis=1))
    return float((1 + np.sum(null >= abs(v.mean()) - 1e-12)) / (n + 1))


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def mns(t):
    return t.replace("-", "$-$", 1) if t.startswith("-") else t


def fpc(v, d=2):
    return mns(f"{v:+.{d}f}") + "\\%"


def fx(r):
    return f"{r:.2f}" if r < 10 else (f"{r:.1f}" if r < 100 else f"{r:.0f}")




def main():
    df = A.relative(A.load("heldout", [m for m, _, _ in MODELS]))
    fin = A.final(df)
    num, rows = {}, {}
    num["QDesignLayers"] = "12"
    num["QNumHeldout"] = str(fin.layer.groupby(fin.model).nunique().sum())
    num["QStopRel"] = "0.01\\%"
    for key, tag, label in MODELS:
        f = fin[fin.model == key]
        num[f"QLayers{tag}"] = str(f.layer.nunique())
        if f.empty or not all((f.method == m).any() for m in GROUPS):
            rows[tag] = None
            continue
        st = {}
        for m in ["gptq", "flip-gptq"] + GROUPS:
            d = f[f.method == m].sort_values("layer")
            v = d.chg_flip.to_numpy()
            st[m] = dict(mean=v.mean(), ci=boot_ci(v), wins=100 * np.mean(v < 0),
                         work=d.work.mean(), p=flip_p(v) if m in GROUPS else None,
                         min=v.min(), max=v.max())
        adj = holm(np.array([st[m]["p"] for m in GROUPS]))
        for m, a in zip(GROUPS, adj):
            st[m]["holm"] = a
        rows[tag] = st
        g = f[f.method == "flip-gptq"].chg_gptq
        num[f"QFlipVsGptq{tag}"] = fpc(-g.mean(), 1).replace("+", "")   # fall, as a positive number
        num[f"QFlipVsGptqMin{tag}"] = f"{-g.max():.1f}\\%"
        num[f"QFlipVsGptqMax{tag}"] = f"{-g.min():.1f}\\%"
        num[f"QLow{tag}"] = fpc(st[LOW]["mean"])
        num[f"QKnee{tag}"] = fpc(st[KNEE]["mean"])
        num[f"QCorr{tag}"] = fpc(st[CORR]["mean"])
        num[f"QRand{tag}"] = fpc(st[RAND]["mean"])
        for nm, m in (("Low", LOW), ("Knee", KNEE), ("Corr", CORR), ("Rand", RAND)):  # unsigned, for prose
            num[f"Q{nm}Abs{tag}"] = f"{abs(st[m]['mean']):.2f}\\%"
        num[f"QLowX{tag}"] = fx(st[LOW]["work"])
        num[f"QKneeX{tag}"] = fx(st[KNEE]["work"])
        num[f"QCtrlX{tag}"] = fx(st[CORR]["work"])
        num[f"QLowWins{tag}"] = f"{st[LOW]['wins']:.0f}\\%"
        num[f"QKneeWins{tag}"] = f"{st[KNEE]['wins']:.0f}\\%"
        num[f"QHolmMax{tag}"] = ("$<$0.001" if max(adj) < 0.001 else f"{max(adj):.3f}")
        # improving pairs on the one-flip optimum
        tot = imp = pos = 0
        for pf in (HERE / "results" / "heldout" / key / "pairs").glob("*.json"):
            p = json.loads(pf.read_text())
            tot, imp, pos = tot + p["pairs"], imp + p["improving"], pos + p["interaction_positive"]
        num[f"QPairsImp{tag}"] = f"{100 * imp / tot:.2g}\\%"   # tiny shares: two significant digits
        num[f"QPairsPos{tag}"] = f"{100 * pos / tot:.0f}\\%"
        # gain partners against random at equal k and passes: ratio of the falls
        num[f"QKneeOverRand{tag}"] = f"{st[KNEE]['mean'] / st[RAND]['mean']:.1f}"
    meta = json.loads((HERE / "instances" / "opt-125m" / "index.json").read_text())
    num["QCalSegments"] = str(meta["nsamples"])
    num["QCalLength"] = f"{meta['seqlen']:,}".replace(",", "{,}")
    num["QSignPatterns"] = f"{FLIP_N:,}".replace(",", "{,}")

    # perplexity, one block binarised at a time
    pfile = HERE / "results" / "ppl.csv"
    if pfile.exists():
        pp = pd.read_csv(pfile)
        for key, tag, label in MODELS:
            q = pp[(pp.model == key) & (pp.blocks != "all")]
            if q.empty:
                continue
            fp = pp[(pp.model == key) & (pp.method == "fp16")].perplexity
            if len(fp):
                num[f"QPplFull{tag}"] = f"{fp.iloc[0]:.2f}"
            t = q.pivot_table(index="blocks", columns="method", values="perplexity")
            num[f"QPplBlocks{tag}"] = str(len(t))
            for m, nm in (("gptq", "Gptq"), ("flip-gptq", "Flip"), (LOW, "Low"), (KNEE, "Knee")):
                if m in t:
                    num[f"QPpl{nm}{tag}"] = f"{t[m].mean():.2f}"
            if "gptq" in t and "flip-gptq" in t:
                num[f"QPplFlipBeatsGptq{tag}"] = f"{100 * np.mean(t['flip-gptq'] < t['gptq']):.0f}\\%"
                num[f"QPplFlipWorse{tag}"] = f"{100 * np.mean(t['flip-gptq'] > t['gptq']):.0f}\\%"
            if KNEE in t and "flip-gptq" in t:
                num[f"QPplKneeBeatsFlip{tag}"] = f"{100 * np.mean(t[KNEE] < t['flip-gptq']):.0f}\\%"
            if LOW in t and "flip-gptq" in t:
                num[f"QPplLowBeatsFlip{tag}"] = f"{100 * np.mean(t[LOW] < t['flip-gptq']):.0f}\\%"

    # the figure of Section 7 (drawn in R by paper_birsak/scripts/make_figures.R): every held-out
    # layer's change against the one-flip optimum, and per method the mean, its 95% CI and the work
    figlab = [(LOW, "Ours: pair gain, k = 12"), (KNEE, "Ours: pair gain, k = 4"),
              (CORR, "Control: correlation, k = 4"), (RAND, "Control: random, k = 4")]
    lay, summ = [], []
    for key, tag, label in MODELS:
        if rows[tag] is None:
            continue
        f = fin[fin.model == key]
        panel = f"{label} model ({num[f'QLayers{tag}']} layers)"
        for m_, lab in figlab:
            for v in f[f.method == m_].chg_flip:
                lay.append({"model": panel, "method": lab, "change": v})
            s_ = rows[tag][m_]
            summ.append({"model": panel, "method": lab, "mean": s_["mean"], "lo": s_["ci"][0], "hi": s_["ci"][1],
                         "work": s_["work"]})
    pd.DataFrame(lay).to_csv(DATA / "quant_layers.csv", index=False)
    pd.DataFrame(summ).to_csv(DATA / "quant_summary.csv", index=False)

    lines = ["% written by analysis/quant_ml/make_paper.py; do not edit"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in num.items()]
    (DATA / "quant_numbers.tex").write_text("\n".join(lines) + "\n")

    labels = [("gptq", "Standard method"), ("flip-gptq", "One-flip descent"),
              (LOW, "Pair-gain groups, lowest error"), (KNEE, "Pair-gain groups, best balance"),
              (CORR, "Groups by correlation"), (RAND, "Random groups")]
    tl = ["\\begin{tabular}{l rrr rrr}", "\\toprule",
          " & \\multicolumn{3}{c}{" + MODELS[0][2] + f" ({num['QLayersOPT']} layers)}} & "
          "\\multicolumn{3}{c}{" + MODELS[1][2] + f" ({num['QLayersQwen']} layers)}} \\\\",
          "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
          "Method & Change & Checks & Wins & Change & Checks & Wins \\\\", "\\midrule"]
    for m, lab in labels:
        cells = []
        for _, tag, _ in MODELS:
            if rows[tag] is None:
                cells += ["?", "?", "?"]
                continue
            s = rows[tag][m]
            if m == "flip-gptq":
                cells += ["0", "1", "--"]
            elif m == "gptq":
                cells += [fpc(s["mean"], 1), "--", f"{s['wins']:.0f}\\%"]
            else:
                cells += [fpc(s["mean"]) + " {\\scriptsize[" + mns(f"{s['ci'][0]:+.2f}") + ", "
                          + mns(f"{s['ci'][1]:+.2f}") + "]}", fx(s["work"]), f"{s['wins']:.0f}\\%"]
        tl.append(lab + " & " + " & ".join(cells) + " \\\\")
    # bottom panel: perplexity with one held-out block binarised at a time
    if all(f"QPplLowBeatsFlip{t}" in num and f"QPplFlipBeatsGptq{t}" in num for _, t, _ in MODELS):
        tl += ["\\midrule",
               "\\multicolumn{7}{@{}l}{\\emph{Perplexity, one block binarised: share of blocks where it falls}} \\\\",
               "Groups ($k = 12$) vs one-flip & \\multicolumn{3}{c}{" + num["QPplLowBeatsFlipOPT"]
               + "} & \\multicolumn{3}{c}{" + num["QPplLowBeatsFlipQwen"] + "} \\\\",
               "One-flip vs standard method & \\multicolumn{3}{c}{" + num["QPplFlipBeatsGptqOPT"]
               + "} & \\multicolumn{3}{c}{" + num["QPplFlipBeatsGptqQwen"] + "} \\\\"]
    tl += ["\\bottomrule", "\\end{tabular}"]
    (DATA / "quant_tab.tex").write_text("\n".join(tl) + "\n")
    for k, v in num.items():
        print(f"{k:24s} {v}")
    print("\n".join(tl))


if __name__ == "__main__":
    main()
