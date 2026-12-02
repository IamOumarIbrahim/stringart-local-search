"""Run the binary quantisation methods on a set of layers and write one CSV per layer.

Every layer gets: RTN, GPTQ, one-flip descent from RTN and from GPTQ, and every group
configuration of the chosen plan, started from the one-flip optimum reached from GPTQ.
One CSV row per method and pass: error E, checks so far, seconds. Finished layers are
skipped, so a stopped run resumes where it stopped.

Usage: python run.py PLAN MODEL [BLOCKS]
  PLAN   design | heldout   (configurations below)
  MODEL  opt-125m | qwen2.5-0.5b
  BLOCKS e.g. 0-1 or 0,4,8 (default: all)
"""
import csv
import json
import sys
import time
from pathlib import Path

import torch

import binq as B

HERE = Path(__file__).resolve().parent
DEV = "cuda"

# (rule, k, pool) per plan. Design: chosen on blocks 0-1 of OPT-125M only.
PLANS = {
    "design": dict(
        configs=[(rule, k, pool) for k in (4, 8, 12)
                 for rule, pool in (("random", None), ("corr", None), ("gain", 64), ("gain", None))],
        max_passes=6, stop_rel=1e-4, save=False),
}
# The held-out plan is fixed from the design results before it runs (see heldout_plan.json).
if (HERE / "heldout_plan.json").exists():
    hp = json.loads((HERE / "heldout_plan.json").read_text())
    PLANS["heldout"] = dict(configs=[tuple(c) for c in hp["configs"]],
                            max_passes=None, stop_rel=hp["stop_rel"], save=True)

FIELDS = ["model", "layer", "block", "name", "rows", "n", "method", "rule", "k", "pool",
          "pass", "E", "checks", "seconds", "flips"]


def method_name(rule, k, pool, passes=None):
    return f"group-{rule}{'' if pool is None else pool}-k{k}" + ("" if passes is None else f"-p{passes}")


def save_S(model, method, layer, S):
    d = HERE / "results" / "S" / model / method
    d.mkdir(parents=True, exist_ok=True)
    torch.save(S.to(torch.int8).cpu(), d / f"{layer}.pt")


def run_layer(plan, model, L, out):
    W = torch.load(HERE / "instances" / model / "W" / f"{L['layer']}.pt").to(DEV, B.DT)
    H = torch.load(HERE / "instances" / model / "H" / f"{L['H']}.pt").to(DEV, B.DT)
    a = B.scale(W)
    base = {"model": model, "layer": L["layer"], "block": L["block"], "name": L["name"],
            "rows": L["rows"], "n": L["n"]}
    recs = []

    def add(method, S=None, **kw):
        r = dict(base, method=method, rule="", k="", pool="", flips="", **kw)
        recs.append(r)
        if S is not None and plan["save"]:
            save_S(model, method, L["layer"], S)

    t = time.time()
    S_rtn = B.rtn(W)
    add("rtn", S_rtn, **{"pass": 0, "E": B.row_errors(W, a, S_rtn, H).sum().item(),
                          "checks": 0, "seconds": time.time() - t})
    t = time.time()
    S_g = B.gptq(W, a, H)
    torch.cuda.synchronize()
    add("gptq", S_g, **{"pass": 0, "E": B.row_errors(W, a, S_g, H).sum().item(),
                         "checks": 0, "seconds": time.time() - t})
    for start, S0 in (("rtn", S_rtn), ("gptq", S_g)):
        Sf, st = B.one_flip(W, a, S0, H)
        add(f"flip-{start}", Sf, **{"pass": 0, "E": B.row_errors(W, a, Sf, H).sum().item(),
                                     "checks": st["checks"], "seconds": st["seconds"]})
        recs[-1]["flips"] = st["flips"]
        if start == "gptq":
            S_f, flip_checks, flip_sec = Sf, st["checks"], st["seconds"]
    if plan["save"]:
        # share of pairs whose joint flip improves the one-flip optimum (16 rows per layer)
        ps = B.pair_stats(W, a, S_f, H, nrows=16)
        pdir = out.parent / "pairs"
        pdir.mkdir(exist_ok=True)
        (pdir / f"{L['layer']}.json").write_text(json.dumps(ps))
    for cfg in plan["configs"]:
        rule, k, pool = cfg[:3]
        passes = cfg[3] if len(cfg) > 3 else None
        name = method_name(rule, k, pool, passes)
        Sx, log = B.group_passes(W, a, S_f, H, k=k, rule=rule, pool=pool,
                                 max_passes=passes or plan["max_passes"],
                                 stop_rel=plan["stop_rel"], chunk=1024)
        for e in log[1:]:
            # work counts the one-flip descent it starts from
            add(name, **{"pass": e["pass"], "E": e["E"], "checks": flip_checks + e["checks"],
                         "seconds": flip_sec + e["seconds"]})
            recs[-1].update(rule=rule, k=k, pool="" if pool is None else pool, flips=e["moves"])
        if plan["save"]:
            save_S(model, name, L["layer"], Sx)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(recs)
    tmp.rename(out)


def main():
    plan_name, model = sys.argv[1], sys.argv[2]
    plan = PLANS[plan_name]
    layers = json.loads((HERE / "instances" / model / "index.json").read_text())["layers"]
    if len(sys.argv) > 3:  # "2-11" or "0,4,8"
        spec = sys.argv[3]
        if "-" in spec:
            lo, hi = map(int, spec.split("-"))
            keep = set(range(lo, hi + 1))
        else:
            keep = set(map(int, spec.split(",")))
        layers = [L for L in layers if L["block"] in keep]
    outdir = HERE / "results" / plan_name / model
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    todo = [L for L in layers if not (outdir / f"{L['layer']}.csv").exists()]
    print(f"{plan_name} {model}: {len(todo)} of {len(layers)} layers to run", flush=True)
    for i, L in enumerate(todo, 1):
        t = time.time()
        run_layer(plan, model, L, outdir / f"{L['layer']}.csv")
        el = time.time() - t0
        print(f"[{i}/{len(todo)}] {L['layer']} {L['rows']}x{L['n']} {time.time() - t:.0f}s  "
              f"elapsed {el / 60:.0f} min, left about {el / i * (len(todo) - i) / 60:.0f} min",
              flush=True)


if __name__ == "__main__":
    main()
