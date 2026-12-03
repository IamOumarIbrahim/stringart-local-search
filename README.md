# Pair gains for escaping one-flip greedy optima in binary least squares

[![Download paper (PDF)](https://img.shields.io/badge/Download-Paper%20(PDF)-red?logo=adobeacrobatreader&logoColor=white)](https://github.com/IamOumarIbrahim/stringart-local-search/raw/main/docs/Pair_Gains_Greedy_Optima.pdf)

Code, data and results for every number of the paper ([PDF](docs/Pair_Gains_Greedy_Optima.pdf)).

A greedy method that flips one variable at a time stops where no single flip helps. Only a
*group move* of linked variables can improve it further, and the gain of a pair says which
variables to group. The paper tests this on two problems:

- **String art.** Choose which of 130,560 strings between 256 pins to draw so that the thread
  looks like a photo. Ruin and recreate lowers the error of the greedy method of Birsak et
  al. (2018) by up to 2.03%.
- **Binary weight quantisation.** Choose the signs of a language model's weights. Groups
  chosen by pair gain lower the layer error on every held-out layer of OPT-125M and
  Qwen2.5-0.5B.

![The string-art moves](docs/fig_moves.png)

## Reproduce the string-art results in one command

**Linux** (64-bit, Intel or AMD):

```sh
git clone https://github.com/IamOumarIbrahim/stringart-local-search.git && cd stringart-local-search && ./StringArt-Linux.sh
```

**Windows** (PowerShell, with [Git](https://git-scm.com/download/win)):

```powershell
git clone https://github.com/IamOumarIbrahim/stringart-local-search.git; cd stringart-local-search; .\StringArt-Windows.bat
```

No Git? Use *Code > Download ZIP*, unpack it and double-click the launcher. Nothing else
needs to be installed, because the programs are ready-made.

A menu asks for a set of images and a method. Every picture is run, drawn, scored and
compared with the paper's own run of it:

```
  [ 1/4] 000000294163   RMS 0.128495  same as the paper
  ...
  Summary: A108 on 4 of 4 held-out images (quick check) finished
    change in error against greedy:   +3.06%    (paper: +3.06%)
    identical to the paper's run:     4 of 4 images
```

Start with **quick check** (4 pictures, a few minutes), then run the 40 held-out images.
Before a long run the menu shows how long it will take and asks first. Ctrl+C stops it, and
finished pictures are reused next time.

## The common algorithm

Both problems use the same group move from a greedy one-flip optimum (Algorithm 1 of the paper):

```
x ← greedy method,  x* ← x
while work is left:
    pick a seed
    G ← seed and its linked partners
    x' ← x with G solved again
    if E(x') < E_ref:  x ← x'
    if E(x) < E(x*):   x* ← x
return x*
```

| | String art | Binary quantisation |
|---|---|---|
| seed | the strings through a random disc | each weight in turn |
| partners | their pin neighbours | the k − 1 weights of largest pair gain |
| solved again by | best-first scan | all 2^k sign patterns |
| E_ref | the error 100 moves earlier (late acceptance) | E(x) |

## Results

**String art**, 40 held-out photographs, against the greedy method:

| Method | Role | Change in error | Work (checks) | CPU time, 40 images |
|---|---|---|---|---|
| Greedy (`Eq1`) | greedy method of Birsak et al., the baseline | 0 | 1.00x | 0.5 h |
| Greedy + marks (`Eq1_marks`) | exact variant, same result | 0 | 0.73x | 0.4 h |
| A64 | lowest error | −2.03% | 11.4x | 11.9 h |
| A63 | best balance of error and work | −1.82% | 2.80x | 2.6 h |
| A13 | lowest error with no more work | −0.54% | 0.65x | 0.4 h |
| A137 | lowest error with at least 5x less work | +0.51% | 0.12x | 0.1 h |
| A108 | lowest error with at least 10x less work | +2.49% | 0.06x | 0.1 h |

Minus means less error. Pictures run one per core, so divide the CPU time by your number of
cores. Per-picture values are in `reference/heldout_results.csv`.

![Error against work for every algorithm tested](docs/fig_pareto.png)

![The greedy method, A64 and A108 on two held-out images](docs/examples.png)

**Binary quantisation**, every held-out layer, against the one-flip optimum:

| Method | OPT-125M (60 layers) | Work | Qwen2.5-0.5B (42 layers) | Work |
|---|---|---|---|---|
| Standard method (GPTQ, binary grid) | +22.7% | | +32.1% | |
| One-flip descent | 0 | 1x | 0 | 1x |
| Pair-gain groups, k = 12 (lowest error) | −2.83% | 328x | −2.36% | 298x |
| Pair-gain groups, k = 4 (best balance) | −1.86% | 3.45x | −1.49% | 3.12x |
| Groups by correlation, k = 4 (control) | −0.64% | 1.46x | −0.65% | 1.40x |
| Random groups, k = 4 (control) | −0.12% | 1.42x | −0.07% | 1.36x |

![Quantisation results per layer](docs/fig_quant.png)

## Check the quantisation numbers

The per-layer results are included, so no GPU is needed to rebuild the paper's numbers:

```sh
cd ml_check
python test_binq.py                     # checks against brute force, seconds
QUANT_PAPER_DATA=. python make_paper.py   # writes quant_numbers.tex and quant_tab.tex
```

The files it writes equal the paper's. To rerun the experiments from scratch (CUDA GPU with
8 GB, `torch`, `transformers`, `datasets`, `pandas`), see [`ml_check/README.md`](ml_check/README.md).

## Check the theory

`theory/` holds the checks behind Table 1 of the paper. Build each with
`g++ -O3 -march=x86-64-v3 -std=c++17`.

| File | Checks |
|---|---|
| `pair_test.cpp` | Propositions 3 and 4 against exact gains, and the share of string pairs that cross a common block |
| `lazy_audit.cpp` | how often lazy evaluation in the greedy method picks the wrong string |
| `twins.cpp` | the number of pixel-identical strings |

## Command line

```sh
./StringArt-Linux.sh --images heldout --method table1 --yes   # all seven methods, no questions
./StringArt-Linux.sh --images quick --method A63 --jobs 4     # one method, 4 pictures at a time
```

`--images` is `heldout`, `quick` or `design`. `--method` is `A64`, `A63`, `A13`, `A137`,
`A108`, `Eq1` (greedy), `Eq1_marks` or `table1` (all seven). On Windows use
`windows\StringArt.exe` with the same options. Each run writes
`results/<images>/<method>/results.csv`, plus the picture, the strings and the log of each image.

## If something goes wrong

| Message | What to do |
|---|---|
| *The ready-made programs are for 64-bit Linux on Intel/AMD* or *This CPU lacks AVX2* | build your own with `sh build/build_linux.sh` (needs `g++` 13 or newer) |
| *FAILED: see .../log.txt* | read the log. Usually a full disk or an interrupted run: delete that picture's folder and run again |
| *DIFFERENT from the paper* | your programs were built with another compiler or flags. The ready-made programs give the paper's values exactly |
| *Permission denied* | `chmod +x StringArt-Linux.sh linux/*` |

## Reproducibility

- Every string-art run uses seed 8 and a cap of 128,000 strings. The programs are
  deterministic and give the paper's RMS error on every picture to 1e-9.
- The Windows programs are built and checked by GitHub Actions (`.github/workflows/build.yml`)
  with the same flags as Linux (`-O3 -march=x86-64-v3`, static).
- The 40 held-out images are COCO val2017 photographs drawn at random (NumPy seed 2027) from
  500, before any was viewed. They are grey, centre-cropped and resized to 512 x 512 (Lanczos).
- The quantisation plan was fixed on design layers before the held-out run.
  `ml_check/results/` holds the SHA-256 of the plan and code at that time.
- Code comments use the numbering of an earlier draft. There, "Eq. (1)" is the greedy method
  (Section 4.1 now), "Proposition 1" is Proposition 3 (diminishing gains), and "Section 7" is
  the quantisation part (Sections 3.3, 4.3 and 6.3). The comments stay unchanged so that the
  recorded checksums still hold.

## Files

| Path | Content |
|---|---|
| `src/algorithms/` | the five string-art algorithms, one file each |
| `src/eq1_baseline.cpp`, `src/eq1_marks.cpp` | the greedy method of Birsak et al. and its exact change-marks variant |
| `src/core.h`, `src/moves.h`, `src/pinmodel.inc` | the shared error code and the pin model (256 pins, 4 tangent strings per pin pair) |
| `src/eq1_birsak.cpp`, `src/stringart.cpp` | the renderer, and the menu that runs, scores and compares |
| `images/heldout/`, `images/design/` | the 40 held-out images, and the 9 design images of Birsak et al. |
| `reference/` | the paper's per-picture values and the method list |
| `ml_check/` | binary weight quantisation: code, plan, per-layer results |
| `theory/` | checks of the theory |
| `linux/`, `windows/` | the ready-made programs |
| `docs/` | the paper and the figures above |

## Credits

The string-art problem, image model and design images are from Birsak, Rist, Wonka and
Musialski, "String Art: Towards Computational Fabrication of String Images", Computer Graphics
Forum 37(2), 2018. The held-out images are from Microsoft COCO (val2017) and keep their
licences. `src/stb_image*.h` are from [stb](https://github.com/nothings/stb) (public domain / MIT).
