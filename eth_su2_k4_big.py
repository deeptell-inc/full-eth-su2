"""Memory-lean version of eth_su2_k4.py for one S^z=m sector at large L (L=18: n=43758).

Same quantities and file format as eth_su2_k4.py, restricted to a few time points.
Differences that keep memory near 30 GB:
  * one dense matrix H + LAM*S^2 is built in place and diagonalised with LAPACK syevr
    (O(n) workspace); S^2 is never stored
  * spins are read from ||S^+ v||^2 = s(s+1) - m(m+1) with a sparse S^+
  * only the spin blocks A[s,s'] (|s-s'|<=1) of S^z_j are kept, then the eigenvectors freed
  * T_p = (1/D0) ph0^T [G(s0,s1,s2) o G(s0,s3,s2)] ph2 with G(a,b,c) = A_ab e^{-itE_b} A_bc,
    two real matrix products per G, nothing cached across spin pairs

Usage: python eth_su2_k4_big.py L m [t1 t2 ...]     (compare with eth_su2_k4.py at L<=14)
"""
import itertools
import sys
import time

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp

from eth_su2_k4 import detrend
from eth_su2_pilot import LAM

import models


def log(msg, t0=[time.time()]):
    print(f"[{time.time()-t0[0]:7.0f}s] {msg}", flush=True)


def blocks(L, m):
    nup = L // 2 + m
    states = np.array([b for b in range(1 << L) if bin(b).count("1") == nup])
    n = len(states)
    look = np.full(1 << L, -1)
    look[states] = np.arange(n)
    ar = np.arange(n)
    M = np.zeros((n, n), order="F")
    Jm = models.Jmatrix(L)
    for i in range(L):
        for j in range(i + 1, L):
            differ = ((states >> i) ^ (states >> j)) & 1
            perm = look[np.where(differ, states ^ ((1 << i) | (1 << j)), states)]
            J = Jm[i, j]
            M[ar, perm] += LAM + 0.5 * J       # LAM*(P_ij - 1/2) + J*(P_ij/2 - 1/4)
            M[ar, ar] -= 0.5 * LAM + 0.25 * J
    M[ar, ar] += LAM * 0.75 * L
    log(f"matrix built, n={n}")
    ev, V = sl.eigh(M, overwrite_a=True, driver="evr", check_finite=False)
    del M
    log("diagonalised")
    # spins from the norm of S^+ v
    up = np.array([b for b in range(1 << L) if bin(b).count("1") == nup + 1])
    look2 = np.full(1 << L, -1)
    look2[up] = np.arange(len(up))
    rows, cols = [], []
    for i in range(L):
        src = np.where(((states >> i) & 1) == 0)[0]
        rows.append(look2[states[src] | (1 << i)])
        cols.append(src)
    Sp = sp.csr_matrix((np.ones(sum(map(len, rows))), (np.concatenate(rows), np.concatenate(cols))), shape=(len(up), n))
    s2 = np.empty(n)
    for a in range(0, n, 2048):
        s2[a:a + 2048] = ((Sp @ V[:, a:a + 2048]) ** 2).sum(0) + m * (m + 1)
    s = np.rint((-1 + np.sqrt(1 + 4 * s2)) / 2).astype(int)
    assert np.abs(s2 - s * (s + 1)).max() < 1e-6, "eigenvectors are not spin eigenstates"
    E = ev - LAM * s * (s + 1)
    sz = ((states >> models.site(L)) & 1) - 0.5
    idx = {int(v): np.where(s == v)[0] for v in np.unique(s)}
    A = {}
    for a in idx:
        Va = V[:, idx[a]]
        for b in (a, a + 1):
            if b in idx:
                blk = Va.T @ (sz[:, None] * V[:, idx[b]])
                if a == b:
                    np.fill_diagonal(blk, 0.0)
                A[a, b] = blk
        del Va
    del V
    log(f"blocks done: D_s = { {a: len(i) for a, i in idx.items()} }")
    return {a: E[i] for a, i in idx.items()}, A


def k4(En, A, times, smax=6, dmin=50):  # wider than eth_su2_k4.py: covers >98% of the sector for L>=12
    blk = lambda a, b: A[a, b] if (a, b) in A else A[b, a].T
    spins = sorted(En)
    en = {a: En[a] - En[a].mean() for a in spins}
    starts = [a for a in spins if a <= smax and len(En[a]) >= dmin and a >= 1]
    paths = {s0: [p for p in itertools.product(*[range(s0 - 2, s0 + 3)] * 3)
                  if all(v in En for v in p) and all(abs(x - y) <= 1 for x, y in zip((s0,) + p, p + (s0,)))] for s0 in starts}
    keys = ("T", "K4", "X12", "cov1", "cov1r", "cov2", "cov2r")
    out = {s0: {k: np.zeros((len(paths[s0]), len(times)), complex) for k in keys} for s0 in starts}
    for it, t in enumerate(times):
        ph = {a: np.exp(1j * t * En[a]) for a in spins}
        u = lambda a, b: ph[a] * ((blk(a, b) ** 2) @ ph[b].conj())  # u_i^{b}(t), i in a
        # T for every unordered pair (a, c); the same number serves s0=a and s0=c
        for a in spins:
            for c in spins:
                if c < a or c - a > 2 or not ({a, c} & set(starts)):
                    continue
                G = {}
                for b in spins:
                    if abs(b - a) <= 1 and abs(b - c) <= 1:
                        X, Y = blk(a, b), blk(b, c)
                        G[b] = (X * np.cos(t * En[b])) @ Y - 1j * ((X * np.sin(t * En[b])) @ Y)
                for s1, s3 in itertools.product(G, G):
                    val = ph[a] @ (G[s1] * G[s3]) @ ph[c]
                    for s0, s2 in {(a, c), (c, a)}:
                        if s0 in starts:
                            out[s0]["T"][paths[s0].index((s1, s2, s3)), it] = val / len(En[s0])
                del G
        for s0 in starts:
            D0 = len(En[s0])
            for ip, (s1, s2, s3) in enumerate(paths[s0]):
                X1 = X2 = X12 = 0.0
                if s2 == s0:
                    x, y = u(s0, s1), u(s0, s3)
                    X1 = (x * y).mean()
                    out[s0]["cov1"][ip, it] = X1 - x.mean() * y.mean()
                    out[s0]["cov1r"][ip, it] = (detrend(x, en[s0]) * detrend(y, en[s0])).mean()
                if s1 == s3:
                    x, y = u(s1, s0).conj(), u(s1, s2).conj()
                    X2 = (x * y).sum() / D0
                    w = len(x) / D0
                    out[s0]["cov2"][ip, it] = X2 - w * x.mean() * y.mean()
                    out[s0]["cov2r"][ip, it] = w * (detrend(x, en[s1]) * detrend(y, en[s1])).mean()
                if s2 == s0 and s1 == s3:
                    X12 = ((ph[s0] ** 2) @ (blk(s0, s1) ** 4) @ (ph[s1].conj() ** 2)) / D0
                out[s0]["X12"][ip, it] = X12
                out[s0]["K4"][ip, it] = out[s0]["T"][ip, it] - X1 - X2 + X12
        log(f"t={t} done")
    res = {"times": np.array(times)}
    for s0 in starts:
        for k in keys:
            res[f"s{s0}_{k}"] = out[s0][k]
        res[f"s{s0}_paths"] = np.array(paths[s0])
        res[f"s{s0}_D0"] = len(En[s0])
        res[f"s{s0}_gap"] = float(np.mean(np.minimum(np.diff(En[s0])[1:], np.diff(En[s0])[:-1]) / np.maximum(np.diff(En[s0])[1:], np.diff(En[s0])[:-1])))
        # mean energy change of the transitions s0 -> s0 +- 1 per unit of C(s0+nu) - C(s0)
        res[f"s{s0}_mu"] = np.array([((blk(s0, b) ** 2) * (En[b][None, :] - En[s0][:, None])).sum() / (blk(s0, b) ** 2).sum() / (b * (b + 1) - s0 * (s0 + 1))
                                     if b in En and b >= 1 else np.nan for b in (s0 - 1, s0 + 1)])
        res[f"s{s0}_g2"] = sum(np.sum(blk(s0, b) ** 2) for b in (s0 - 1, s0, s0 + 1) if b in En) / len(En[s0])
    return res


if __name__ == "__main__":
    L, m = int(sys.argv[1]), int(sys.argv[2])
    times = [float(x) for x in sys.argv[3:]] or [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    with np.errstate(all="ignore"):  # Accelerate BLAS raises spurious FP flags in matmul
        En, A = blocks(L, m)
        if L >= 18:  # keep the expensive part: energies and operator blocks
            np.savez(f"blocks_L{L}_m{m}.npz" if models.MODEL == "chain" else f"blocks_L{L}_m{m}_{models.tag()}.npz", **{f"E{a}": e for a, e in En.items()}, **{f"A{a}_{b}": x for (a, b), x in A.items()})
            log("blocks saved")
        res = k4(En, A, times)
    assert all(np.isfinite(v).all() for k, v in res.items() if not k.endswith("_mu"))  # mu is NaN where a neighbour sector is absent
    name = f"k4big_L{L}_m{m}_{models.tag()}.npz"
    np.savez(name, **res)
    log(f"saved {name}")
