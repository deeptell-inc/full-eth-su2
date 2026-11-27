"""Spin-1 chain: blocks of S^z_j between total-spin sectors, in the format of eth_su2_k4_big.blocks.

H = sum_i J1(i) S_i.S_{i+1} + J2 sum_i S_i.S_{i+2}, open chain,
J1(i) = 1 + 0.2 f(i mod 3) with f = (0, +1, -1), J2 = 0.5.
The period-3 modulation breaks reflection for every L (odd L included), so SU(2) is the only symmetry.
The probe sits at site j = 3 for every L, so its local couplings and its distance to the nearer edge do not change with L.

Everything downstream (cycle sums, recoupling weights) depends only on total spins and is reused unchanged.

SPIN1=tb selects the integrable control: the uniform Takhtajan-Babujian chain,
H = sum_i [S_i.S_{i+1} - (S_i.S_{i+1})^2], which is SU(2) symmetric and Bethe-ansatz solvable.

Usage: python spin1.py L [t1 t2 ...]     -> k4all_L{L}_<tag>.npz     (all spins, including paths through s=0)
       python spin1.py L m1              -> k4big_L{L}_m1_<tag>.npz  (S^z=1 sector only, wider range of s0)
       python spin1.py L pilot           -> pilot_L{L}_<tag>.json    (every S^z sector, t=0 sums for unresolved ensembles)
"""
import os
import sys

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp

import eth_su2_k4_big as big
from eth_su2_pilot import LAM

F3 = (0.0, 1.0, -1.0)
VARIANT = os.environ.get("SPIN1", "chain")
assert VARIANT in ("chain", "tb")
tag = lambda: "spin1" if VARIANT == "chain" else "spin1tb"


def Jmatrix(L):
    J = np.zeros((L, L))
    for i in range(L - 1):
        J[i, i + 1] = 1.0 + (0.2 * F3[i % 3] if VARIANT == "chain" else 0.0)
    if VARIANT == "chain":
        for i in range(L - 2):
            J[i, i + 2] = 0.5
    return J


def biquadratic(L):
    """coefficient of (S_i.S_j)^2"""
    B = np.zeros((L, L))
    if VARIANT == "tb":
        for i in range(L - 1):
            B[i, i + 1] = -1.0
    return B


def _two_site():
    """S.S and (S.S)^2 for two spins 1 as tensors [a', b', a, b] in the digit basis (digit d <-> m = d - 1)"""
    m = np.array([-1.0, 0.0, 1.0]); sz = np.diag(m); sp_ = np.diag([np.sqrt(2.0)] * 2, -1)   # S^+ raises the digit
    ss = np.kron(sz, sz) + 0.5 * (np.kron(sp_, sp_.T) + np.kron(sp_.T, sp_))
    return ss.reshape(3, 3, 3, 3), (ss @ ss).reshape(3, 3, 3, 3)


SS, SS2 = _two_site()


def add_pairs(M, states, dg, look, h_of):
    """M += sum_{i<j} h_of(i, j), a two-site operator given as a tensor [a', b', a, b]; look maps a state to its row"""
    L = dg.shape[1]
    for i in range(L):
        for j in range(i + 1, L):
            h = h_of(i, j)
            for a in range(3):
                for b in range(3):
                    rows = None
                    for a2 in range(3):
                        b2 = a + b - a2
                        if 0 <= b2 < 3 and h[a2, b2, a, b] != 0.0:
                            if rows is None:
                                rows = np.where((dg[:, i] == a) & (dg[:, j] == b))[0]
                            M[look[states[rows] + (a2 - a) * 3 ** i + (b2 - b) * 3 ** j], rows] += h[a2, b2, a, b]


def site(L):
    return 3      # same site for every L: a fixed distance from the left edge and fixed local couplings


def kappa(L):
    return Jmatrix(L).sum() / (L * (L - 1))


def Jsite(L):
    J = Jmatrix(L)
    return float((J + J.T)[site(L)].sum())


def digits(L):
    st = np.arange(3 ** L)
    return st, (st[:, None] // 3 ** np.arange(L)[None, :]) % 3   # digit 0,1,2  <->  m = -1,0,+1


def sector(L, m):
    """eigenvalues of H, total spins, eigenvectors and the diagonal of S^z_j in the sector S^z = m"""
    st, dig = digits(L)
    keep = (dig.sum(1) - L) == m
    states, dg = st[keep], dig[keep]
    n = len(states)
    look = np.full(3 ** L, -1)
    look[states] = np.arange(n)
    ar = np.arange(n)
    M = np.zeros((n, n), order="F")
    Jm, Bq = Jmatrix(L), biquadratic(L)
    add_pairs(M, states, dg, look, lambda i, j: (2 * LAM + Jm[i, j]) * SS + Bq[i, j] * SS2)   # S^2 = 2L + 2 sum_{i<j} S_i.S_j
    M[ar, ar] += LAM * 2 * L
    big.log(f"spin-1 matrix built, n={n}")
    ev, V = sl.eigh(M, overwrite_a=True, driver="evr", check_finite=False)
    del M
    big.log("diagonalised")
    if m < L:
        up = st[(dig.sum(1) - L) == m + 1]
        look2 = np.full(3 ** L, -1)
        look2[up] = np.arange(len(up))
        rows, cols = [], []
        for i in range(L):
            src = np.where(dg[:, i] < 2)[0]
            rows.append(look2[states[src] + 3 ** i]); cols.append(src)
        Sp = sp.csr_matrix((np.full(sum(map(len, rows)), np.sqrt(2.0)), (np.concatenate(rows), np.concatenate(cols))), shape=(len(up), n))
        s2 = np.empty(n)
        for a in range(0, n, 2048):
            s2[a:a + 2048] = ((Sp @ V[:, a:a + 2048]) ** 2).sum(0) + m * (m + 1)
    else:
        s2 = np.full(n, float(L * (L + 1)))
    s = np.rint((-1 + np.sqrt(1 + 4 * s2)) / 2).astype(int)
    assert np.abs(s2 - s * (s + 1)).max() < 1e-6, "eigenvectors are not spin eigenstates"
    return ev - LAM * s * (s + 1), s, V, dg[:, site(L)] - 1.0


def blocks(L, m):
    E, s, V, sz = sector(L, m)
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
    big.log(f"blocks done: D_s = { {a: len(i) for a, i in idx.items()} }")
    return {a: E[i] for a, i in idx.items()}, A


def pilot(L):
    """t=0 crossing and cactus sums of S^z_j in every S^z sector, in the format of eth_su2_pilot.run"""
    from eth_su2_pilot import analyse, ensembles
    res = {"L": L, "model": tag(), "sectors": {}}
    for m in range(L + 1):
        E, s, V, sz = sector(L, m)
        res["sectors"][m] = {"dim": len(E), "sz": analyse(V.T @ (sz[:, None] * V), E, s)}
    res["ensembles"] = {"sz": ensembles(res, "sz")}
    return res


def full_space(L):
    """Dense H, S^2, S^x_j, S^z_j on all 3^L states (validation only)."""
    st, dg = digits(L)
    n = len(st); mz = dg - 1.0
    H, S2 = np.zeros((n, n)), np.eye(n) * 2.0 * L
    Jm, Bq = Jmatrix(L), biquadratic(L)
    add_pairs(H, st, dg, st, lambda i, j: Jm[i, j] * SS + Bq[i, j] * SS2)
    add_pairs(S2, st, dg, st, lambda i, j: 2 * SS)
    j0 = site(L)
    Sx = np.zeros((n, n))
    rows = np.where(dg[:, j0] < 2)[0]
    Sx[rows + 3 ** j0, rows] = np.sqrt(2.0) / 2; Sx[rows, rows + 3 ** j0] = np.sqrt(2.0) / 2
    return H, S2, Sx, np.diag(mz[:, j0])


if __name__ == "__main__":
    import json
    from eth_su2_k4_s0 import blocks_all
    L = int(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] in ("m1", "pilot") else "all"
    times = [float(x) for x in sys.argv[2:]] if mode == "all" and len(sys.argv) > 2 else [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    with np.errstate(all="ignore"):
        if mode == "pilot":
            name = f"pilot_L{L}_{tag()}.json"; json.dump(pilot(L), open(name, "w"), indent=1)
        elif mode == "m1":   # wider range of s0 than the default, so that 98% of the sector is covered at every L
            name = f"k4big_L{L}_m1_{tag()}.npz"; np.savez(name, **big.k4(*blocks(L, 1), times, smax=7, dmin=25))
        else:
            name = f"k4all_L{L}_{tag()}.npz"; np.savez(name, **big.k4(*blocks_all(L, blocks), times))
    big.log(f"saved {name}")
