"""Binary weight quantisation of one layer as binary least squares, and the methods compared.

Problem. W (R x n) is a layer's weight and H (n x n) the Gram matrix of its inputs. With a
fixed scale alpha_i = mean |w_i| per row, a binary weight is Q = diag(alpha) S with
S in {-1, +1}^(R x n), and the layer-wise error is

    E(S) = sum_i r_i^T H r_i,    r_i = w_i - alpha_i s_i .

E is a sum over rows, and each row is an independent binary quadratic problem (the
separability of Proposition 3 with one row per component). All rows are solved in parallel.

Flipping s_ij changes r_ij by d_ij = 2 alpha_i s_ij, and with u_i = H r_i kept up to date
its gain (the fall in E) is

    g_ij = -(2 d_ij u_ij + d_ij^2 H_jj),

one call to the gain oracle (a "check"), as in the paper. Flipping a set F of one row
changes E by sum_{a in F} (2 d_a u_a + d_a^2 H_aa) + 2 sum_{a<b in F} d_a d_b H_ab, so the
interaction of a pair is I_ab = -2 d_a d_b H_ab: on a one-flip optimum (all g <= 0) a pair
improves only if I_ab > |g_a| + |g_b|, which needs H_ab != 0.

Methods: round to nearest (RTN), GPTQ (Frantar et al., 2023) with the same binary grid,
one-flip descent (best single flip per row until none helps, the analogue of the greedy
method), and group passes (exact re-optimisation of groups of k variables chosen by their
coupling |H_ab|, or at random as a control).
"""
import itertools
import time

import torch

DT = torch.float64


def scale(W):
    return W.abs().mean(dim=1)


def row_errors(W, alpha, S, H):
    Rm = W - alpha[:, None] * S
    return ((Rm @ H) * Rm).sum(dim=1)


def rtn(W):
    S = torch.sign(W)
    S[S == 0] = 1
    return S


def gptq(W, alpha, H, blocksize=128, percdamp=0.01, actorder=True):
    """GPTQ with the binary grid {-alpha_i, +alpha_i}. Returns S."""
    W = W.clone()
    H = H.clone()
    n = W.shape[1]
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = None
    if actorder:
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]
    damp = percdamp * torch.mean(torch.diag(H))
    H += damp * torch.eye(n, dtype=H.dtype, device=H.device)
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True)
    S = torch.zeros_like(W)
    for i1 in range(0, n, blocksize):
        i2 = min(i1 + blocksize, n)
        W1 = W[:, i1:i2].clone()
        E1 = torch.zeros_like(W1)
        Hi = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i]
            s = torch.sign(w)
            s[s == 0] = 1
            S[:, i1 + i] = s
            err = (w - alpha * s) / Hi[i, i]
            W1[:, i:] -= err[:, None] * Hi[i, i:][None, :]
            E1[:, i] = err
        W[:, i2:] -= E1 @ Hinv[i1:i2, i2:]
    if perm is not None:
        inv = torch.argsort(perm)
        S = S[:, inv]
    return S


def _tol(W, H):
    # an improvement must exceed 1e-12 of the row's scale, to stay clear of rounding noise
    return 1e-12 * ((W @ H) * W).sum(dim=1).clamp_min(1e-30)


def one_flip(W, alpha, S, H):
    """Best single flip per row until no flip has positive gain. Returns S, stats."""
    t0 = time.time()
    S = S.clone()
    R, n = W.shape
    U = (W - alpha[:, None] * S) @ H
    dH = torch.diag(H)
    tol = _tol(W, H)
    done = torch.zeros(R, dtype=torch.bool, device=W.device)
    rows = torch.arange(R, device=W.device)
    checks, flips, rounds = 0, 0, 0
    while True:
        checks += int((~done).sum()) * n
        rounds += 1
        d = 2 * alpha[:, None] * S
        delta = 2 * d * U + d * d * dH
        best, j = delta.min(dim=1)
        act = (best < -tol) & ~done
        done |= ~act
        if not act.any():
            break
        r, jj = rows[act], j[act]
        dj = d[r, jj]
        S[r, jj] = -S[r, jj]
        U[r] += dj[:, None] * H[jj]
        flips += int(act.sum())
        if rounds % 256 == 0:  # refresh u against drift
            U = (W - alpha[:, None] * S) @ H
    return S, {"checks": checks, "flips": flips, "rounds": rounds, "seconds": time.time() - t0}


def groups_linked(H, k, normalise=False):
    A = H.abs().clone()
    if normalise:
        dg = torch.diag(H).clamp_min(1e-30).sqrt()
        A = A / dg[:, None] / dg[None, :]
    A.fill_diagonal_(-1.0)
    nb = torch.topk(A, k - 1, dim=1).indices
    seeds = torch.arange(H.shape[0], device=H.device)[:, None]
    return torch.cat([seeds, nb], dim=1)


def groups_random(n, k, gen, device):
    """For each seed j, k-1 other variables uniformly at random."""
    other = torch.rand(n, n, generator=gen, device="cpu").to(device)
    other.fill_diagonal_(2.0)  # never pick j itself
    nb = torch.topk(-other, k - 1, dim=1).indices
    seeds = torch.arange(n, device=device)[:, None]
    return torch.cat([seeds, nb], dim=1)


def _patterns(k, device):
    P = torch.tensor(list(itertools.product([0, 1], repeat=k))[1:], dtype=DT, device=device)
    pairs = [(a, b) for a in range(k) for b in range(a + 1, k)]
    pa = torch.tensor([p[0] for p in pairs], device=device, dtype=torch.long)
    pb = torch.tensor([p[1] for p in pairs], device=device, dtype=torch.long)
    PP = P[:, pa] * P[:, pb]
    return P, PP, pa, pb


def group_passes(W, alpha, S, H, k, rule, max_passes=8, stop_rel=1e-4, seed=8, chunk=None,
                 pool=None):
    """Exact re-optimisation of groups of k variables, one group per seed variable.

    A pass visits every variable once as a seed, in a random order, and replaces the
    group's values in every row by the best of all 2^k assignments (all 2^k - 1 flip
    patterns are checked, the empty pattern is free). Passes repeat until one lowers E by
    less than stop_rel of E or max_passes is reached. rule: linked | corr | random | gain.
    gain: in each row, the seed's partners are the k-1 variables whose joint flip with it
    gains most (Proposition 4), searched over all variables or, with pool=m, over the m
    variables most correlated with the seed; each pair evaluated is one check.
    Returns S and one record per pass (checks so far, E, seconds).
    """
    t0 = time.time()
    S = S.clone()
    R, n = W.shape
    dev = W.device
    gen = torch.Generator().manual_seed(seed)
    P, PP, pa, pb = _patterns(k, dev)
    T = P.shape[0]
    tol = _tol(W, H)
    if rule == "linked":
        G = groups_linked(H, k)
    elif rule == "corr":
        G = groups_linked(H, k, normalise=True)
    elif rule == "gain" and pool:
        Pool = groups_linked(H, pool + 1, normalise=True)[:, 1:]
    rows = torch.arange(R, device=dev)
    E = row_errors(W, alpha, S, H).sum().item()
    log = [{"pass": 0, "checks": 0, "E": E, "seconds": 0.0, "moves": 0}]
    checks = 0
    chunk = chunk or R
    for p in range(1, max_passes + 1):
        if rule == "random":
            G = groups_random(n, k, gen, dev)
        order = torch.randperm(n, generator=gen).tolist()
        U = (W - alpha[:, None] * S) @ H
        dH = torch.diag(H)
        moves = 0
        for j in order:
            if rule == "gain":
                # partners of seed j in each row: the k-1 variables whose joint flip with j
                # gains most, g_j + g_b + I_jb (Proposition 4); n - 1 pair checks per row
                cand = Pool[j] if pool else torch.arange(n, device=dev)
                dj = 2 * alpha * S[:, j]
                dc = 2 * alpha[:, None] * S[:, cand]
                pg = -(2 * dc * U[:, cand] + dc * dc * dH[cand]) - 2 * dj[:, None] * dc * H[j, cand][None, :]
                if not pool:
                    pg[:, j] = -float("inf")
                idx_r = torch.cat([torch.full((R, 1), j, device=dev),
                                   cand[torch.topk(pg, k - 1, dim=1).indices]], dim=1)
                checks += (len(cand) - (0 if pool else 1)) * R
            else:
                idx_r = G[j][None, :].expand(R, k)
            for c0 in range(0, R, chunk):
                c1 = min(R, c0 + chunk)
                idx = idx_r[c0:c1]
                rr = rows[c0:c1, None]
                Hs = H[idx[:, :, None], idx[:, None, :]]
                s = S[rr, idx]
                u = U[rr, idx]
                d = 2 * alpha[c0:c1, None] * s
                lin = (2 * d * u + d * d * dH[idx]) @ P.T
                pv = d[:, pa] * d[:, pb] * Hs[:, pa, pb]
                delta = lin + 2 * (pv @ PP.T)
                best, t = delta.min(dim=1)
                ok = best < -tol[c0:c1]
                if not ok.any():
                    continue
                F = P[t] * ok[:, None]
                dF = d * F
                S[rr, idx] = s * (1 - 2 * F)
                U[c0:c1] += torch.einsum("rk,rkn->rn", dF, H[idx])
                moves += int(ok.sum())
            checks += T * R
        En = row_errors(W, alpha, S, H).sum().item()
        log.append({"pass": p, "checks": checks, "E": En, "seconds": time.time() - t0,
                    "moves": moves})
        if (E - En) < stop_rel * E:
            break
        E = En
    return S, log


def pair_stats(W, alpha, S, H, nrows=64, seed=0):
    """On a one-flip optimum: share of variable pairs whose joint flip lowers E.

    A pair (a, b) of one row improves iff g_a + g_b + I_ab > 0 with I_ab = -2 d_a d_b H_ab.
    Also returns the share of pairs with I_ab > 0 (necessary, given g <= 0).
    """
    gen = torch.Generator().manual_seed(seed)
    R, n = W.shape
    pick = torch.randperm(R, generator=gen)[:nrows].to(W.device)
    Wp, ap, Sp = W[pick], alpha[pick], S[pick]
    U = (Wp - ap[:, None] * Sp) @ H
    tol = _tol(Wp, H)
    dH = torch.diag(H)
    improving, positive, total = 0, 0, 0
    iu = torch.triu_indices(n, n, 1, device=W.device)
    for i in range(Wp.shape[0]):
        d = 2 * ap[i] * Sp[i]
        g = -(2 * d * U[i] + d * d * dH)
        I = -2 * (d[:, None] * d[None, :]) * H
        pg = g[:, None] + g[None, :] + I
        improving += int((pg[iu[0], iu[1]] > tol[i]).sum())
        positive += int((I[iu[0], iu[1]] > 0).sum())
        total += iu.shape[1]
    return {"pairs": total, "improving": improving, "interaction_positive": positive}
