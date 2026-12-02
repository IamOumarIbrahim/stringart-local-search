"""Group size sweep on the design layers only (OPT-125M blocks 0-1), 2026-12-02.

Question (Oumar): which k gives the most error reduction per unit of work? The design grid
tested k = 4, 8, 12 only, and k = 4 (the smallest) was the most efficient, so the optimum may be
below it. Here: pair-gain groups with the 64-variable pool (gain64), k = 2..6, up to 3 passes,
from the one-flip optimum reached from GPTQ, as in run.py. Held-out layers are not touched.
Writes results/ksweep_design.csv (one row per layer, k and pass).
"""
import csv, json, time
from pathlib import Path
import torch
import binq as B

HERE = Path(__file__).resolve().parent
L = [l for l in json.loads((HERE / "instances/opt-125m/index.json").read_text())["layers"] if l["block"] <= 1]
out = HERE / "results" / "ksweep_design.csv"
rows = []
t0 = time.time()
for n_, lay in enumerate(L, 1):
    W = torch.load(HERE / f"instances/opt-125m/W/{lay['layer']}.pt").to("cuda", B.DT)
    H = torch.load(HERE / f"instances/opt-125m/H/{lay['H']}.pt").to("cuda", B.DT)
    a = B.scale(W)
    Sf, st = B.one_flip(W, a, B.gptq(W, a, H), H)
    Ef = B.row_errors(W, a, Sf, H).sum().item()
    for k in (2, 3, 4, 5, 6):
        _, log = B.group_passes(W, a, Sf, H, k=k, rule="gain", pool=64, max_passes=3, stop_rel=0, chunk=1024)
        for e in log[1:]:
            rows.append({"layer": lay["layer"], "k": k, "pass": e["pass"], "chg_flip": 100 * (e["E"] / Ef - 1),
                         "work": (st["checks"] + e["checks"]) / st["checks"]})
    print(f"[{n_}/{len(L)}] {lay['layer']} {time.time() - t0:.0f}s", flush=True)
with out.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("written", out)
