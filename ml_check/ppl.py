"""WikiText-2 test perplexity of a model whose block linear layers are replaced by binary
weights diag(alpha) S from results/S/<model>/<method>/, or by full precision ("fp16").

The layers are quantised independently from full-precision inputs (as collected), so every
method solves exactly the same layer problems. Segments of 2048 tokens, as in GPTQ.

Usage: python ppl.py MODEL METHOD[@LO-HI] [...]   (MODEL: opt-125m | qwen2.5-0.5b)
  METHOD@LO-HI binarises only blocks LO to HI and keeps the others in full precision.
Appends to results/ppl.csv.
"""
import csv
import json
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
NAMES = {"opt-125m": "facebook/opt-125m", "qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B"}
SEQLEN = 2048


def perplexity(model, ids):
    nseg = ids.numel() // SEQLEN
    nll = 0.0
    with torch.no_grad():
        for i in range(nseg):
            x = ids[:, i * SEQLEN:(i + 1) * SEQLEN].to("cuda")
            # the head in chunks of 256 positions: Qwen's 151,936 logits per token in float for
            # all 2,048 positions at once need more memory than an 8 GB GPU has to spare
            hidden = model.model(x).last_hidden_state[0]
            for c0 in range(0, SEQLEN - 1, 256):
                c1 = min(SEQLEN - 1, c0 + 256)
                logits = model.lm_head(hidden[c0:c1]).float()
                nll += torch.nn.functional.cross_entropy(logits, x[0, c0 + 1:c1 + 1], reduction="sum").item()
    return float(torch.exp(torch.tensor(nll / (nseg * (SEQLEN - 1))))), nseg


def main():
    model_tag, methods = sys.argv[1], sys.argv[2:]
    name = NAMES[model_tag]
    index = json.loads((HERE / "instances" / model_tag / "index.json").read_text())["layers"]
    tok = AutoTokenizer.from_pretrained(name)
    test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    ids = tok("\n\n".join(test["text"]), return_tensors="pt").input_ids
    out = HERE / "results" / "ppl.csv"
    new = not out.exists()
    for spec in methods:
        method, _, blocks = spec.partition("@")
        lo, hi = map(int, blocks.split("-")) if blocks else (0, 10**6)
        t = time.time()
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("cuda").eval()
        if method != "fp16":
            mods = {}
            for mn, mod in model.named_modules():
                if isinstance(mod, torch.nn.Linear) and ".layers." in mn:
                    blk = int(mn.split(".layers.")[1].split(".")[0])
                    mods[f"{blk:02d}.{mn.split('.')[-1]}"] = mod
            for L in [L for L in index if lo <= L["block"] <= hi]:
                W = torch.load(HERE / "instances" / model_tag / "W" / f"{L['layer']}.pt")
                S = torch.load(HERE / "results" / "S" / model_tag / method / f"{L['layer']}.pt")
                Q = W.abs().mean(dim=1, keepdim=True) * S.float()
                mods[L["layer"]].weight.data.copy_(Q.to(torch.float16))
        p, nseg = perplexity(model, ids)
        print(f"{model_tag} {spec}: perplexity {p:.2f} ({nseg} segments, {time.time() - t:.0f}s)",
              flush=True)
        with out.open("a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["model", "method", "blocks", "perplexity", "segments"])
                new = False
            w.writerow([model_tag, method, blocks or "all", f"{p:.4f}", nseg])
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
