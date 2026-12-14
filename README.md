<div align="center">

# Pair Gains for Escaping One-Flip Greedy Optima in Binary Least Squares

**Oumar Ibrahim** — University of Sharjah

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red?logo=adobeacrobatreader&logoColor=white)](docs/Pair_Gains_Greedy_Optima.pdf)
![Status](https://img.shields.io/badge/Status-Research-black)
![C++](https://img.shields.io/badge/C%2B%2B-17-black)
![Python](https://img.shields.io/badge/Python-3.10%2B-black)
![License](https://img.shields.io/badge/License-MIT-black)

<p align="center">
  <img src="docs/fig_moves.png" alt="String-art move generation using pair gains" width="800">
</p>

*Figure 1: Group move construction using seed discs and linked partner strings to escape one-flip local optima.*

</div>

## Summary

Greedy algorithms that flip one binary variable at a time stop at local optima where no single flip improves the objective. Escaping these points requires coordinated group moves on linked variables, and the pairwise gain matrix identifies which variables to flip together. This repository implements and evaluates pair-gain local search on two distinct binary least-squares problems: string-art portrait synthesis and neural network binary weight quantization. On 40 held-out images, ruin-and-recreate local search reduces string-art reconstruction error by up to 2.03% over greedy baselines while lowering layer quantization error across all held-out layers in Open Pre-trained Transformer (OPT-125M) and Qwen2.5-0.5B.

## Key results

The tables below summarize the reconstruction improvements and computational efficiency on both benchmark tasks.

Pair-gain ruin and recreate reduces string-art root mean square (RMS) error across 40 held-out photographs compared to the baseline greedy method of Birsak et al. (2018).

| Method | Role | Error Change / % | Work / relative checks | CPU Time / h |
|---|---|---:|---:|---:|
| Greedy (`Eq1`) | Greedy baseline of Birsak et al. | 0.00 | 1.00x | 0.5 |
| Greedy + marks (`Eq1_marks`) | Exact baseline variant with change marks | 0.00 | 0.73x | 0.4 |
| A64 | Lowest error method | −2.03 | 11.40x | 11.9 |
| A63 | Best balance of error and work | −1.82 | 2.80x | 2.6 |
| A13 | Lowest error with reduced work | −0.54 | 0.65x | 0.4 |
| A137 | Fast variant with over 5x work reduction | +0.51 | 0.12x | 0.1 |
| A108 | Fastest variant with over 10x work reduction | +2.49 | 0.06x | 0.1 |

Pair-gain group search outperforms standard binary Generative Pre-trained Transformer Post-Training Quantization (GPTQ) and one-flip descent on all held-out transformer layers.

| Method | OPT-125M Error / % | OPT-125M Work / relative checks | Qwen2.5-0.5B Error / % | Qwen2.5-0.5B Work / relative checks |
|---|---:|---:|---:|---:|
| Standard GPTQ (binary grid) | +22.70 | n/a | +32.10 | n/a |
| One-flip descent baseline | 0.00 | 1.00x | 0.00 | 1.00x |
| Pair-gain groups ($k = 12$) | −2.83 | 328.00x | −2.36 | 298.00x |
| Pair-gain groups ($k = 4$) | −1.86 | 3.45x | −1.49 | 3.12x |
| Groups by correlation ($k = 4$) | −0.64 | 1.46x | −0.65 | 1.40x |
| Random groups ($k = 4$) | −0.12 | 1.42x | −0.07 | 1.36x |

## Figures

<p align="center">
  <img src="docs/fig_pareto.png" alt="Pareto frontier of string-art algorithms" width="750"><br>
  <em>Figure 2: Error reduction against computational cost across all evaluated string-art algorithms.</em>
</p>

<p align="center">
  <img src="docs/examples.png" alt="Visual string-art comparisons" width="750"><br>
  <em>Figure 3: Qualitative comparisons between the greedy baseline, A64, and fast A108 on held-out test images.</em>
</p>

<p align="center">
  <img src="docs/fig_quant.png" alt="Binary quantization per-layer errors" width="750"><br>
  <em>Figure 4: Relative quantization error per layer across OPT-125M and Qwen2.5-0.5B architectures.</em>
</p>

## Reproduce

The repository includes pre-built 64-bit binaries for Linux and Windows x86-64 systems with AVX2 support.

### String art reproduction

Run the interactive launcher to benchmark methods on held-out or design images:

```bash
# Clone the repository
git clone https://github.com/IamOumarIbrahim/stringart-local-search.git
cd stringart-local-search

# On Linux
./StringArt-Linux.sh

# On Windows (PowerShell)
.\StringArt-Windows.bat
```

To run non-interactively from the command line:

```bash
# Run all seven methods on the 40 held-out images
./StringArt-Linux.sh --images heldout --method table1 --yes

# Run a single algorithm on 4 CPU threads
./StringArt-Linux.sh --images quick --method A63 --jobs 4
```

### Quantization and theory verification

Verify the neural network quantization benchmarks and mathematical propositions without a GPU:

```bash
# Verify quantization tables from included per-layer results
cd ml_check
python test_binq.py
QUANT_PAPER_DATA=. python make_paper.py

# Verify theoretical bounds and proposition checks
cd ../theory
g++ -O3 -march=x86-64-v3 -std=c++17 pair_test.cpp -o pair_test && ./pair_test
g++ -O3 -march=x86-64-v3 -std=c++17 lazy_audit.cpp -o lazy_audit && ./lazy_audit
g++ -O3 -march=x86-64-v3 -std=c++17 twins.cpp -o twins && ./twins
```

<details>
<summary>Repository layout</summary>

```text
├── docs/             # Research paper PDF and figures
├── images/           # Design and held-out benchmark image datasets
├── linux/            # Pre-compiled Linux x86-64 binaries
├── ml_check/         # Binary quantization benchmarks and verification scripts
├── reference/        # Ground-truth experimental results from paper runs
├── src/              # C++ source code for string-art algorithms and renderers
├── theory/           # C++ verification scripts for theoretical bounds
├── windows/          # Pre-compiled Windows x86-64 binaries
├── StringArt-Linux.sh   # Linux benchmark launcher
└── StringArt-Windows.bat # Windows benchmark launcher
```

</details>

## Citation

```bibtex
@misc{ibrahim2026pairgains,
  author       = {Oumar Ibrahim},
  title        = {Pair Gains for Escaping One-Flip Greedy Optima in Binary Least Squares},
  institution  = {University of Sharjah},
  year         = {2026},
  howpublished = {\url{https://github.com/IamOumarIbrahim/stringart-local-search}}
}
```

## Affiliation & License

Oumar Ibrahim, University of Sharjah. Released under the [MIT License](LICENSE).
