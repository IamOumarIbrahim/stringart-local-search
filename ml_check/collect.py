"""Collect layer-wise binary quantisation instances from a pretrained language model.

For every linear layer inside the transformer blocks we save its weight W (rows x n) and
the Gram matrix H = (2/N) sum_t x_t x_t^T of its inputs over N calibration tokens, as in
GPTQ (Frantar et al., 2023). The layer-wise error of a quantised weight Q is then
E(Q) = tr((W - Q) H (W - Q)^T), a binary least-squares problem once Q = diag(alpha) S with
S in {-1, +1}^(rows x n). Layers that read the same input (q, k, v; gate, up) share one H.

Calibration: 128 segments of 2048 tokens from WikiText-2 train, drawn with seed 0.

Usage: python collect.py facebook/opt-125m
"""
import json
import random
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
NSAMPLES, SEQLEN, SEED = 128, 2048, 0

# Layers that read the same input as another layer reuse its H.
SHARED = {"k_proj": "q_proj", "v_proj": "q_proj", "up_proj": "gate_proj"}


def tag_of(model_name: str) -> str:
    return model_name.split("/")[-1].lower()


def calibration(tok) -> torch.Tensor:
    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ids = tok("\n\n".join(data["text"]), return_tensors="pt").input_ids[0]
    rng = random.Random(SEED)
    starts = [rng.randint(0, len(ids) - SEQLEN - 1) for _ in range(NSAMPLES)]
    return torch.stack([ids[s:s + SEQLEN] for s in starts])


def main(model_name: str) -> None:
    out = HERE / "instances" / tag_of(model_name)
    (out / "W").mkdir(parents=True, exist_ok=True)
    (out / "H").mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    dtype = torch.float32 if "opt" in model_name else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(dev).eval()
    batches = calibration(tok)

    # Linear layers inside the blocks: names like model.decoder.layers.3.fc1
    linears = {}
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and ".layers." in name:
            block = int(name.split(".layers.")[1].split(".")[0])
            short = name.split(".")[-1]
            linears[name] = (block, short, mod)

    grams, counts, hooks = {}, {}, []
    for name, (block, short, mod) in linears.items():
        if short in SHARED:
            continue
        key = f"{block:02d}.{short}"

        def hook(m, inp, outp, key=key):
            x = inp[0].reshape(-1, inp[0].shape[-1]).float()
            if key not in grams:
                grams[key] = torch.zeros(x.shape[1], x.shape[1], device=dev)
                counts[key] = 0
            grams[key].addmm_(x.T, x)
            counts[key] += x.shape[0]

        hooks.append(mod.register_forward_hook(hook))

    t0 = time.time()
    base = model.model  # skip the language-model head: its logits are not needed
    with torch.no_grad():
        for i in range(NSAMPLES):
            base(batches[i:i + 1].to(dev))
            if (i + 1) % 32 == 0:
                print(f"  calibration {i + 1}/{NSAMPLES}  {time.time() - t0:.0f}s", flush=True)
    for h in hooks:
        h.remove()

    for key, g in grams.items():
        torch.save((2.0 / counts[key]) * g.cpu(), out / "H" / f"{key}.pt")
    index = []
    for name, (block, short, mod) in linears.items():
        key = f"{block:02d}.{SHARED.get(short, short)}"
        layer = f"{block:02d}.{short}"
        torch.save(mod.weight.detach().float().cpu(), out / "W" / f"{layer}.pt")
        index.append({"layer": layer, "block": block, "name": short, "H": key,
                      "rows": mod.weight.shape[0], "n": mod.weight.shape[1]})
    meta = {"model": model_name, "nsamples": NSAMPLES, "seqlen": SEQLEN, "seed": SEED,
            "calibration": "wikitext-2-raw-v1 train", "layers": index}
    (out / "index.json").write_text(json.dumps(meta, indent=1))
    print(f"saved {len(index)} layers, {len(grams)} Gram matrices to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
