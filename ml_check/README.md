# Binary weight quantisation (Sections 3.3, 4.3 and 6.3 of the paper)

The paper's analysis applied to layer-wise binary quantisation of two language models,
OPT-125M and Qwen2.5-0.5B. For a linear layer with weight W and input Gram matrix H, the
binary weight is Q = diag(alpha) S with S in {-1, +1} and alpha_i = mean |w_i| (fixed), and
the layer error is E(S) = tr((W - Q) H (W - Q)^T), a binary least-squares problem that
separates over the rows. The CSV files of every run are in `results/`, and the layer lists
are in `instances/<model>/index.json`, so the quantisation numbers can be checked without a GPU.

## Files

| File | What it does |
|---|---|
| `binq.py` | the problem and the methods: RTN, GPTQ with the binary grid, one-flip descent, group passes (partners by exact pair gain, by correlation, or at random), the share of improving pairs |
| `collect.py` | W and H of every linear layer in the transformer blocks, from 128 segments of 2,048 WikiText-2 train tokens (seed 0) |
| `run.py` | runs the methods on a set of layers, one CSV per layer |
| `choose_plan.py` | fixes the held-out plan from the design layers only (OPT-125M blocks 0 and 1) |
| `heldout_plan.json` | the plan as fixed before the held-out run |
| `analyze.py` | summaries per method |
| `ppl.py` | WikiText-2 test perplexity with one block binarised at a time |
| `make_paper.py` | the quantisation numbers and Table 4 of the paper |
| `test_binq.py` | checks of `binq.py` against brute force |
| `results/` | `design/` and `heldout/` per-layer CSVs, `heldout/*/pairs/` improving-pair counts, `ppl.csv`, summaries, and the SHA-256 of the plan and code at the time the held-out run started |

## Reproduce

Needs a CUDA GPU (8 GB is enough) and Python with `torch`, `transformers`, `datasets` and `pandas`.

```sh
python collect.py facebook/opt-125m        # about 1 GB of W and H in instances/
python collect.py Qwen/Qwen2.5-0.5B        # about 3.7 GB
python run.py design opt-125m 0-1          # design layers, about 30 min
python choose_plan.py                      # writes heldout_plan.json (the released one is the original)
python run.py heldout opt-125m 2-11        # about 30 min
python run.py heldout qwen2.5-0.5b 0,4,8,12,16,20   # about 1.5 h
python ppl.py opt-125m fp16 gptq@2-2 flip-gptq@2-2 group-gain-k12-p5@2-2 group-gain64-k4-p2@2-2   # and so on per block
QUANT_PAPER_DATA=. python make_paper.py    # numbers and table, from results/
```

All computations run in double precision. `python test_binq.py` (CPU, seconds) checks on small
random instances that group passes with k = n reach the exact optimum found by enumeration,
that one-flip descent leaves no improving flip, and that the pair gain g_a + g_b + I_ab equals
the change of E recomputed directly.
