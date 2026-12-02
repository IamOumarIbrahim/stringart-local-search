"""Summaries of the quantisation runs.

Usage: python analyze.py design opt-125m
       python analyze.py heldout opt-125m qwen2.5-0.5b

For every method: mean over layers of the change in error against the one-flip optimum
reached from GPTQ (flip-gptq, the converged one-at-a-time solution), in percent, and of its
work in checks as a multiple of flip-gptq's. Group methods are reported after each pass
(a method that stopped early keeps its last value).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def load(plan, models):
    frames = []
    for m in models:
        for f in sorted((HERE / "results" / plan / m).glob("*.csv")):
            frames.append(pd.read_csv(f))
    return pd.concat(frames, ignore_index=True)


def final(df):
    """Last pass of every method on every layer."""
    return df.sort_values("pass").groupby(["model", "layer", "method"], as_index=False).last()


def relative(df):
    ref = df[df.method == "flip-gptq"].set_index(["model", "layer"])
    g = df[df.method == "gptq"].set_index(["model", "layer"])["E"]
    out = df.join(ref[["E", "checks"]].rename(columns={"E": "E_flip", "checks": "W_flip"}),
                  on=["model", "layer"])
    out = out.join(g.rename("E_gptq"), on=["model", "layer"])
    out["chg_flip"] = 100 * (out.E / out.E_flip - 1)
    out["chg_gptq"] = 100 * (out.E / out.E_gptq - 1)
    out["work"] = out.checks / out.W_flip
    return out


def per_pass(df, max_passes):
    """Group methods: value after pass p on every layer, carrying the last pass forward."""
    rows = []
    grp = df[df.method.str.startswith("group")]
    for (model, layer, method), d in grp.groupby(["model", "layer", "method"]):
        d = d.sort_values("pass")
        for p in range(1, max_passes + 1):
            r = d[d["pass"] <= p].iloc[-1]
            rows.append({"model": model, "layer": layer, "method": method, "pass": p,
                         "chg_flip": r.chg_flip, "chg_gptq": r.chg_gptq, "work": r.work})
    return pd.DataFrame(rows)


def main():
    plan, models = sys.argv[1], sys.argv[2:]
    df = relative(load(plan, models))
    fin = final(df)
    pd.set_option("display.width", 200)
    print(f"{plan}: {fin.layer.nunique()} layers of {', '.join(models)}")
    s = fin.groupby("method").agg(chg_flip=("chg_flip", "mean"), chg_gptq=("chg_gptq", "mean"),
                                  work=("work", "mean"), wins=("chg_flip", lambda x: (x < 0).sum()),
                                  layers=("chg_flip", "size"))
    print(s.sort_values("chg_flip").round(3).to_string())
    pp = per_pass(df, int(df["pass"].max()))
    t = pp.groupby(["method", "pass"]).agg(chg_flip=("chg_flip", "mean"), work=("work", "mean"))
    print(t.unstack("pass").round(3).to_string())
    out = HERE / "results" / f"summary_{plan}.csv"
    s.to_csv(out)
    t.to_csv(HERE / "results" / f"passes_{plan}.csv")
    print("written", out)


if __name__ == "__main__":
    main()
