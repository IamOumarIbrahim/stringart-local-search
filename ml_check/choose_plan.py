"""Fix the held-out plan from the design results (OPT-125M, blocks 0-1) only.

Candidates: every group configuration of the design plan, stopped after p = 1..6 passes.
Roles, as in the paper:
  lowest error   the candidate with the lowest mean change against flip-gptq
  best balance   the knee (paper Eq. knee) of the Pareto front of mean work against mean change
Controls, at the best balance's k and pass count: groups linked by correlation (corr) and
random groups, to test whether choosing the group by its interactions matters.
Writes heldout_plan.json, which run.py reads.
"""
import json
from pathlib import Path

import numpy as np

import analyze as A

HERE = Path(__file__).resolve().parent


def parse(method):
    rule, k = method[len("group-"):].rsplit("-k", 1)
    pool = None
    for r in ("random", "corr", "gain"):
        if rule.startswith(r):
            pool = int(rule[len(r):]) if rule[len(r):] else None
            rule = r
    return rule, int(k), pool


def main():
    df = A.relative(A.load("design", ["opt-125m"]))
    pp = A.per_pass(df, 6)
    m = pp.groupby(["method", "pass"]).agg(e=("chg_flip", "mean"), w=("work", "mean")).reset_index()
    m = m.drop_duplicates(subset=["method", "e", "w"])  # a method that stopped adds no point
    low = m.sort_values(["e", "w"]).iloc[0]
    pts = m[["w", "e"]].to_numpy()
    front = [i for i, (w, e) in enumerate(pts)
             if not any((w2 <= w and e2 <= e and (w2 < w or e2 < e)) for w2, e2 in pts)]
    F = m.iloc[front]
    F = F[F.e <= 0]
    lw = np.log(F.w)
    wh = (lw - lw.min()) / (lw.max() - lw.min())
    eh = (F.e - F.e.min()) / (F.e.max() - F.e.min())
    knee = F.assign(k=1 - wh - eh).sort_values("k", ascending=False).iloc[0]
    rule_l, k_l, pool_l = parse(low.method)
    rule_k, k_k, pool_k = parse(knee.method)
    configs = [(rule_l, k_l, pool_l, int(low["pass"])),
               (rule_k, k_k, pool_k, int(knee["pass"])),
               ("corr", k_k, None, int(knee["pass"])),
               ("random", k_k, None, int(knee["pass"]))]
    plan = {"configs": configs, "stop_rel": 1e-4,
            "roles": {"lowest error": A_name(configs[0]), "best balance": A_name(configs[1]),
                      "control, linked by correlation": A_name(configs[2]),
                      "control, random": A_name(configs[3])},
            "design": {"lowest error": {"change": low.e, "work": low.w},
                       "best balance": {"change": knee.e, "work": knee.w, "knee": knee.k},
                       "front": F[["method", "pass", "e", "w"]].to_dict("records")}}
    (HERE / "heldout_plan.json").write_text(json.dumps(plan, indent=1, default=float))
    print(json.dumps(plan, indent=1, default=float))


def A_name(c):
    rule, k, pool, passes = c
    return f"group-{rule}{'' if pool is None else pool}-k{k}-p{passes}"


if __name__ == "__main__":
    main()
