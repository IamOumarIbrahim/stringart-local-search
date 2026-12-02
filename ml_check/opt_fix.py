"""Exploratory check after the held-out run (2026-12-02, Oumar's request), not part of the plan.

On OPT-125M, one-flip descent lowers the layer error but raises perplexity against the standard
method (GPTQ) on most blocks, and the groups start from that worse point. Two candidate fixes, run
on the held-out layers of both models with the best-balance groups (gain64, k = 4, 2 passes):
  fix-group      groups started straight from the GPTQ result, with no one-flip descent
  fix-damp-flip  one-flip descent on the damped Gram matrix H + 1% mean(diag H) I, as GPTQ damps
  fix-damp-group the same, then the groups on the damped matrix
Writes results/S/<model>/<method>/ (for ppl.py) and results/opt_fix.csv (layer error under the
undamped H, the objective of the paper).
"""
import csv
import json
import time
from pathlib import Path

import torch

import binq as B

HERE = Path(__file__).resolve().parent
PLAN = {"opt-125m": set(range(2, 12)), "qwen2.5-0.5b": {0, 4, 8, 12, 16, 20}}


def save(model, method, layer, S):
    d = HERE / "results" / "S" / model / method
    d.mkdir(parents=True, exist_ok=True)
    torch.save(S.to(torch.int8).cpu(), d / f"{layer}.pt")


def main():
    out = HERE / "results" / "opt_fix.csv"
    rows = []
    t0 = time.time()
    for model, blocks in PLAN.items():
        layers = [L for L in json.loads((HERE / "instances" / model / "index.json").read_text())["layers"]
                  if L["block"] in blocks]
        for n_, L in enumerate(layers, 1):
            W = torch.load(HERE / "instances" / model / "W" / f"{L['layer']}.pt").to("cuda", B.DT)
            H = torch.load(HERE / "instances" / model / "H" / f"{L['H']}.pt").to("cuda", B.DT)
            a = B.scale(W)
            Hd = H + 0.01 * torch.diag(H).mean() * torch.eye(H.shape[0], dtype=B.DT, device="cuda")
            Sg = B.gptq(W, a, H)
            S1, _ = B.group_passes(W, a, Sg, H, k=4, rule="gain", pool=64, max_passes=2, stop_rel=1e-4, chunk=1024)
            Sfd, _ = B.one_flip(W, a, Sg, Hd)
            S2, _ = B.group_passes(W, a, Sfd, Hd, k=4, rule="gain", pool=64, max_passes=2, stop_rel=1e-4, chunk=1024)
            Eg = B.row_errors(W, a, Sg, H).sum().item()
            for meth, S in (("fix-group", S1), ("fix-damp-flip", Sfd), ("fix-damp-group", S2)):
                save(model, meth, L["layer"], S)
                rows.append({"model": model, "layer": L["layer"], "method": meth,
                             "chg_gptq": 100 * (B.row_errors(W, a, S, H).sum().item() / Eg - 1)})
            print(f"{model} [{n_}/{len(layers)}] {L['layer']} {time.time() - t0:.0f}s", flush=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("written", out)


if __name__ == "__main__":
    main()
