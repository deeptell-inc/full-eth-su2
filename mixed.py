"""Mixed-component 4-point sums of the vector operator S_j from the stored S^z path data.

Wigner-Eckart: <a m|T_q|b m'> = <s_b m'; 1 q | s_a m> R_ab. The stored path sums were made
from A = S^z_j in the S^z=1 sector (multiplet-diagonal part removed), so a cycle of reduced
elements is the stored cycle divided by C_p = prod <s_b 1; 1 0 | s_a 1>. In the SU(2)-
invariant ensemble of spin-s0 multiplets, any component string (q1,q2,q3,q4) is then
    M_q(t) = sum_p  W_q(p) / ((2 s0 + 1) C_p)  *  T_p(t)
with W_q(p) the sum over m of the four Clebsch-Gordan coefficients along path p.
No new diagonalisation: S^x never has to be built.

Cartesian strings: T_{+-1} = -+(S^x +- i S^y)/sqrt2, so S^x = (T_{-1} - T_{+1})/sqrt2.
"""
import functools
import itertools

import numpy as np
from sympy import Rational
from sympy.physics.wigner import clebsch_gordan


@functools.lru_cache(None)
def cg(sb, mb, q, sa, ma):
    """<sb mb; 1 q | sa ma> for integer spins"""
    return float(clebsch_gordan(sb, 1, sa, mb, q, ma))


@functools.lru_cache(None)
def weight(s0, p, q):
    """W_q(p) / ((2 s0 + 1) C_p) for path p = (s1, s2, s3) from s0 and spherical string q"""
    cyc = (s0,) + p + (s0,)
    # stored blocks are S^z=1-sector elements, except those touching s=0 (taken from S^z=0)
    C = np.prod([cg(b, mm, 0, a, mm) for a, b in zip(cyc, cyc[1:]) for mm in [0 if 0 in (a, b) else 1]])
    if sum(q) != 0 or abs(C) < 1e-14:
        return 0.0
    W = 0.0
    for m0 in range(-s0, s0 + 1):
        m, term = m0, 1.0
        for (a, b), qq in zip(zip(cyc, cyc[1:]), q):
            mb = m - qq                      # <a m|T_q|b mb> needs m = mb + q
            if abs(mb) > b:
                term = 0.0
                break
            term *= cg(b, mb, qq, a, m)
            m = mb
        W += term
    return W / ((2 * s0 + 1) * C)


X = {-1: 1 / np.sqrt(2), 1: -1 / np.sqrt(2)}  # S^x in spherical components
STRINGS = {  # Cartesian string -> list of (coefficient, spherical string)
    "zzzz": [(1.0, (0, 0, 0, 0))],
    "xxzz": [(X[a] * X[b], (a, b, 0, 0)) for a, b in itertools.product((-1, 1), repeat=2)],
    "xzxz": [(X[a] * X[b], (a, 0, b, 0)) for a, b in itertools.product((-1, 1), repeat=2)],
    "xzzx": [(X[a] * X[b], (a, 0, 0, b)) for a, b in itertools.product((-1, 1), repeat=2)],
}


def path_weights(s0, paths, name):
    return np.array([sum(c * weight(s0, tuple(int(v) for v in p), q) for c, q in STRINGS[name]) for p in paths])


def combine(d, s0, name, key):
    """sum over paths of weight * stored path quantity (key = 'T', 'K4', ...)"""
    return path_weights(s0, d[f"s{s0}_paths"], name) @ d[f"s{s0}_{key}"]


def full_space(L):
    """Dense H, S^2, S^x_j, S^z_j on all 2^L states (validation only)."""
    n = 1 << L
    st, ar = np.arange(n), np.arange(1 << L)
    H, S2 = np.zeros((n, n)), np.eye(n) * 0.75 * L
    import models
    Jm = models.Jmatrix(L)
    for i in range(L):
        for j in range(i + 1, L):
            differ = ((st >> i) ^ (st >> j)) & 1
            perm = np.where(differ, st ^ ((1 << i) | (1 << j)), st)
            S2[ar, perm] += 1.0
            S2[ar, ar] -= 0.5
            J = Jm[i, j]
            H[ar, perm] += 0.5 * J
            H[ar, ar] -= 0.25 * J
    j0 = models.site(L)
    Sx = np.zeros((n, n))
    Sx[ar, st ^ (1 << j0)] = 0.5
    return H, S2, Sx, np.diag(((st >> j0) & 1) - 0.5)


def brute(L, s0, times, full_space=full_space):
    """M (all multiplets) and K4 (all four multiplets distinct) from explicit S^x_j, S^z_j."""
    H, S2, Sx, Sz = full_space(L)
    ev, V = np.linalg.eigh(H + 0.0137 * S2)
    s2 = np.einsum("ij,ij->j", V, S2 @ V)
    s = np.rint((-1 + np.sqrt(1 + 4 * s2)) / 2).astype(int)
    E = np.einsum("ij,ij->j", V, H @ V)
    lev = np.cumsum(np.r_[0, np.diff(ev) > 1e-9])          # multiplet label of each eigenvector
    assert all((lev == l).sum() == 2 * s[lev == l][0] + 1 for l in np.unique(lev)), "multiplets not resolved"
    same = (lev[:, None] == lev[None, :]) * 1.0
    Ax, Az = (V.T @ O @ V * (1 - same) for O in (Sx, Sz))  # multiplet-diagonal part removed
    sel = s == s0
    out = {}
    for name, (a, b, c, d) in {"zzzz": (Az,) * 4, "xxzz": (Ax, Ax, Az, Az), "xzxz": (Ax, Az, Ax, Az), "xzzx": (Ax, Az, Az, Ax)}.items():
        M, K, Xc = [], [], []
        for t in times:
            ph = np.exp(1j * t * E)
            at, ct = ph[:, None] * a * ph.conj()[None, :], ph[:, None] * c * ph.conj()[None, :]
            P1, P2 = at @ b, ct @ d                          # indices (i,k) and (k,i)
            tot = np.sum(P1[sel] * P2.T[sel])
            c1 = np.sum((P1 * same)[sel] * P2.T[sel])        # i and k in one multiplet
            c2 = np.sum(at[sel] * (((b @ ct) * same) @ d).T[sel])  # j and l in one multiplet
            c12 = 0.0
            for l0 in np.unique(lev[sel]):                   # both
                I = np.where(lev == l0)[0]
                U = at[I][:, :, None] * b[:, I][None, :, :]              # (i, j, k)
                W = ct[I][:, :, None] * d[:, I][None, :, :]              # (k, l, i)
                c12 += np.einsum("ijk,jl,kli->", U, same, W, optimize=True)
            M.append(tot / sel.sum())
            K.append((tot - c1 - c2 + c12) / sel.sum())
            Xc.append(c12 / sel.sum())
        out[name] = (np.array(M), np.array(K), np.array(Xc))
    return out


if __name__ == "__main__":
    from eth_su2_k4_s0 import blocks_all
    from eth_su2_k4_big import k4
    L, times = 10, [0.0, 0.7, 1.6]
    with np.errstate(all="ignore"):
        d = k4(*blocks_all(L), times, smax=6, dmin=1)
    for s0 in (1, 2, 3):
        with np.errstate(all="ignore"):
            ref = brute(L, s0, times)
        worst = 0.0
        for name in STRINGS:
            M, K, Xc = combine(d, s0, name, "T"), combine(d, s0, name, "K4"), combine(d, s0, name, "X12")
            worst = max(worst, np.abs(M - ref[name][0]).max(), np.abs(K - ref[name][1]).max(), np.abs(Xc - ref[name][2]).max())
        iso = combine(d, s0, "zzzz", "T") - sum(combine(d, s0, n, "T") for n in ("xxzz", "xzxz", "xzzx"))
        print(f"L={L} s0={s0}: max |reduced formula - full-space brute force| over M, K4, crossing, 4 strings = {worst:.2e}; isotropy {np.abs(iso).max():.1e}")
