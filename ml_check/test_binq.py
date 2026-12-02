"""Checks of binq.py on small random instances (CPU, a few seconds).

1. Group passes with k = n reach the exact optimum found by enumerating all 2^n assignments.
2. One-flip descent ends where no single flip has positive gain.
3. The gain of a group flip from binq's formulas equals the change of E recomputed directly.
"""
import itertools

import torch

import binq as B


def main():
    torch.manual_seed(0)
    n, R = 8, 6
    X = torch.randn(50, n, dtype=B.DT)
    X[:, 1] += X[:, 0]  # correlated inputs, a dense H
    H = X.T @ X
    W = torch.randn(R, n, dtype=B.DT)
    a = B.scale(W)
    S1, _ = B.one_flip(W, a, B.rtn(W), H)
    U = (W - a[:, None] * S1) @ H
    d = 2 * a[:, None] * S1
    assert (-(2 * d * U + d * d * torch.diag(H))).max() <= 1e-9, "one-flip descent left an improving flip"
    S2, log = B.group_passes(W, a, S1, H, k=n, rule="linked", max_passes=2)
    best = 0.0
    for i in range(R):
        best += min(((W[i] - a[i] * torch.tensor(s, dtype=B.DT)) @ H @ (W[i] - a[i] * torch.tensor(s, dtype=B.DT))).item()
                    for s in itertools.product([-1, 1], repeat=n))
    assert abs(log[-1]["E"] - best) <= 1e-9 * best, (log[-1]["E"], best)
    # a pair flip: binq's pair gain g_a + g_b + I_ab against direct recomputation
    i, p, q = 0, 2, 5
    e0 = B.row_errors(W, a, S1, H)[i].item()
    S3 = S1.clone()
    S3[i, p] *= -1
    S3[i, q] *= -1
    e1 = B.row_errors(W, a, S3, H)[i].item()
    g = -(2 * d[i] * U[i] + d[i] * d[i] * torch.diag(H))
    pair = (g[p] + g[q] - 2 * d[i, p] * d[i, q] * H[p, q]).item()
    assert abs((e0 - e1) - pair) <= 1e-9 * max(1.0, abs(e0)), (e0 - e1, pair)
    print(f"ok: exact optimum {best:.6f} reached; one-flip optimum checked; pair gain identity holds")


if __name__ == "__main__":
    main()
