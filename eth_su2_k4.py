"""Spin-path-resolved 4th-order sums of S^z_j on the time slice (t,0,t,0).

Everything is built from the off-diagonal part of A = S^z_j in the eigenbasis of one
S^z=m sector (so these are NOT the physical OTOC, which also has kappa_1 terms).
A conserves m, every index of a 4-cycle appears twice, so eigenvector signs cancel.

For a path p = (s0 -> s1 -> s2 -> s3 -> s0), with B_ij(t) = A_ij exp(it(E_i-E_j)):
  T_p   = (1/D0) sum_{i,j,k,l} B_ij A_jk B_kl A_li          adjacent indices distinct
  X1_p  = [s2=s0] (1/D0) sum_i u_i^{s1} u_i^{s3}            the i=k terms
  X2_p  = [s1=s3] (1/D0) sum_j conj(u_j^{s0} u_j^{s2})      the j=l terms
  X12_p = [both]  (1/D0) sum_ij A_ij^4 exp(2it(E_i-E_j))    crossing
  K4_p  = T_p - X1_p - X2_p + X12_p                         all four indices distinct (exact)
with u_i^{s}(t) = sum_{j in s} A_ij^2 exp(it(E_i-E_j)). Full ETH is the claim that
X1, X2 factorise into products of the means f = <u>, and that X12 is small.

Usage: python eth_su2_k4.py L m tmax nt [J2a J2b]
"""
import itertools
import sys
import time

import numpy as np

from eth_su2_pilot import build, diag


def cg2(sa, sb, m):
    """|<sa m | sb m; 1 0>|^2"""
    if sa == sb + 1:
        return (sa * sa - m * m) / ((2 * sb + 1) * sa)
    if sa == sb:
        return m * m / (sb * (sb + 1.0))
    return (sb * sb - m * m) / (sb * (2 * sb + 1.0))


def sector(L, m, J2a, J2b):
    H, S2, sz, _, _ = build(L, m, J2a, J2b)
    E, s, V = diag(H, S2)
    A = V.T @ (sz[:, None] * V)
    np.fill_diagonal(A, 0.0)
    return E, s, A


def detrend(u, e):  # remove a cubic trend in energy from a complex row-sum vector
    if len(u) < 16:
        return u - u.mean()
    fit = lambda y: np.polyval(np.polyfit(e, y, 3), e)
    return u - fit(u.real) - 1j * fit(u.imag)


def k4_paths(E, s, A, s0, times):
    idx = {int(v): np.where(s == v)[0] for v in np.unique(s)}
    blk = lambda a, b: A[np.ix_(idx[a], idx[b])]
    en = {a: E[i] - E[i].mean() for a, i in idx.items()}
    paths = [p for p in itertools.product(*[range(s0 - 2, s0 + 3)] * 3)
             if all(v in idx for v in p) and all(abs(a - b) <= 1 for a, b in zip((s0,) + p, p + (s0,)))]
    D0 = len(idx[s0])
    out = {k: np.zeros((len(paths), len(times)), complex) for k in ("T", "K4", "X12", "cov1", "cov1r", "cov2", "cov2r")}
    for it, t in enumerate(times):
        ph = {a: np.exp(1j * t * E[i]) for a, i in idx.items()}
        P, U = {}, {}

        def prod(a, b, c):  # B^{[ab]}(t) A^{[bc]}
            if (a, b, c) not in P:
                with np.errstate(all="ignore"):  # Accelerate BLAS raises spurious FP flags
                    P[a, b, c] = (ph[a][:, None] * blk(a, b) * ph[b].conj()[None, :]) @ blk(b, c)
            return P[a, b, c]

        def u(a, b):  # u_i^{b}(t) for i in a
            if (a, b) not in U:
                U[a, b] = ph[a] * ((blk(a, b) ** 2) @ ph[b].conj())
            return U[a, b]

        for ip, (s1, s2, s3) in enumerate(paths):
            T = np.sum(prod(s0, s1, s2) * prod(s2, s3, s0).T) / D0
            X1 = X2 = X12 = 0.0
            if s2 == s0:
                a, b = u(s0, s1), u(s0, s3)
                X1 = (a * b).mean()
                out["cov1"][ip, it] = X1 - a.mean() * b.mean()
                out["cov1r"][ip, it] = (detrend(a, en[s0]) * detrend(b, en[s0])).mean()
            if s1 == s3:
                a, b = u(s1, s0).conj(), u(s1, s2).conj()
                X2 = (a * b).sum() / D0
                w = len(a) / D0
                out["cov2"][ip, it] = X2 - w * a.mean() * b.mean()
                out["cov2r"][ip, it] = w * (detrend(a, en[s1]) * detrend(b, en[s1])).mean()
            if s2 == s0 and s1 == s3:
                X12 = ((ph[s0] ** 2) @ (blk(s0, s1) ** 4) @ (ph[s1].conj() ** 2)) / D0
            out["T"][ip, it], out["X12"][ip, it] = T, X12
            out["K4"][ip, it] = T - X1 - X2 + X12
    out["paths"] = np.array(paths)
    out["D0"] = D0
    out["g2"] = np.sum(blk(s0, s0 - 1) ** 2 if s0 - 1 in idx else 0) / D0 + sum(
        np.sum(blk(s0, b) ** 2) / D0 for b in (s0, s0 + 1) if b in idx)  # k2(0) from s0, all paths
    return out


def selfcheck():
    # (1) brute force over all index quadruples in a tiny sector
    E, s, A = sector(8, 1, 0.6, 0.9)
    t = 0.7
    o = k4_paths(E, s, A, 2, [t])
    B = A * np.exp(1j * t * (E[:, None] - E[None, :]))
    n = len(E)
    i, j, k, l = np.ix_(*[np.arange(n)] * 4)
    distinct = (i != k) & (j != l)  # adjacent ones are distinct because diag(A)=0
    full = B[:, :, None, None] * A[None, :, :, None] * B[None, None, :, :] * A.T[:, None, None, :]
    for ip, (s1, s2, s3) in enumerate(o["paths"]):
        mask = (s[i] == 2) & (s[j] == s1) & (s[k] == s2) & (s[l] == s3)
        assert abs((full * mask).sum() / o["D0"] - o["T"][ip, 0]) < 1e-10
        assert abs((full * (mask & distinct)).sum() / o["D0"] - o["K4"][ip, 0]) < 1e-10
    # (2) Wigner-Eckart: path sums at m=2 and m=1 differ by the product of CG factors
    o1 = k4_paths(*sector(10, 1, 0.6, 0.9), 3, [t])
    o2 = k4_paths(*sector(10, 2, 0.6, 0.9), 3, [t])
    n_checked = 0
    for ip, p in enumerate(o1["paths"]):
        cyc = (3,) + tuple(p) + (3,)
        if min(cyc) < 2:
            continue
        ratio = np.prod([np.sqrt(cg2(a, b, 2) / cg2(a, b, 1)) for a, b in zip(cyc, cyc[1:])])
        jp = [q for q, pp in enumerate(o2["paths"]) if tuple(pp) == tuple(p)][0]
        assert abs(o2["K4"][jp, 0] - ratio * o1["K4"][ip, 0]) < 1e-9 * max(1, abs(o1["K4"][ip, 0])), (p, ratio)
        n_checked += 1
    print(f"selfcheck ok: brute-force quadruple sums (L=8) and CG ratios on {n_checked} paths (L=10)")


if __name__ == "__main__":
    selfcheck()
    L, m, tmax, nt = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    J2a, J2b = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 else (0.6, 0.9)
    times = np.linspace(0, tmax, nt)
    t0 = time.time()
    E, s, A = sector(L, m, J2a, J2b)
    res = {"times": times}
    for s0 in range(max(m, 1), 6):
        if (s == s0).sum() < 100:
            continue
        for k, v in k4_paths(E, s, A, s0, times).items():
            res[f"s{s0}_{k}"] = v
    name = f"k4_L{L}_m{m}_J2_{J2a}_{J2b}.npz"
    np.savez(name, **res)
    print(f"L={L} m={m} done in {time.time()-t0:.0f}s -> {name}")
