"""U(1) control for the product part of xyxy: an XXZ chain that conserves only S^z_tot.

Claim under test: the part of <S^x S^y S^x S^y>_m in which eigenstates coincide (C1 + C2 - Xc below)
equals -1/(8L), i.e. -2/L in units of 1/16, up to fluctuation terms that vanish with the sector dimension.
Pass criterion, fixed before the first run: relative deviation from -2/L below 10% at L=14 and smaller
at L=14 than at L=10; mean gap ratio above 0.5 (nonintegrable). For xzxz the same part is zero.
Usage: python3 u1_check.py
"""
import itertools
import numpy as np

DELTA, J2 = 0.6, (0.6, 0.9)  # anisotropy on every bond; alternating next-nearest couplings as in the SU(2) chain


def sector(L, m):
    return [sum(1 << i for i in c) for c in itertools.combinations(range(L), L // 2 + m)]


def ham(L, m):
    st = sector(L, m); ix = {s: n for n, s in enumerate(st)}; H = np.zeros((len(st),) * 2)
    bonds = [(i, i + 1, 1.0) for i in range(L - 1)] + [(i, i + 2, J2[i % 2]) for i in range(L - 2)]
    for n, s in enumerate(st):
        for i, k, J in bonds:
            bi, bk = s >> i & 1, s >> k & 1
            H[n, n] += J * DELTA * (0.25 if bi == bk else -0.25)
            if bi != bk:
                H[ix[s ^ (1 << i) ^ (1 << k)], n] += J / 2
    return st, H


def run(L, m=1, j=None):
    j = L // 2 - 1 if j is None else j
    S = {}
    for mm in (m - 1, m, m + 1):
        st, H = ham(L, mm); E, U = np.linalg.eigh(H)
        sz = (U**2 * (np.array([s >> j & 1 for s in st]) - 0.5)[:, None]).sum(0)
        S[mm] = (st, E, U, sz)
    st, E, U, sz = S[m]; D = len(st)

    def raise_lower(mm):  # |<k|S^+_j or S^-_j|i>|^2 for k in sector mm, i in sector m
        st2, _, U2, _ = S[mm]; ix = {s: n for n, s in enumerate(st2)}; up = mm > m
        P = np.zeros((len(st2), D))
        for n, s in enumerate(st):
            if (s >> j & 1) != up:
                P[ix[s ^ (1 << j)], n] = 1
        return (U2.T @ P @ U) ** 2

    a2, b2 = raise_lower(m + 1), raise_lower(m - 1)
    C1 = -(sz**2).mean() / 4
    C2 = (-(a2 * S[m + 1][3][:, None]).sum() + (b2 * S[m - 1][3][:, None]).sum()) / (8 * D)
    Xc = -((a2**2).sum() + (b2**2).sum()) / (16 * D)
    g = np.diff(E); r = (np.minimum(g[1:], g[:-1]) / np.maximum(g[1:], g[:-1]))[D // 4: 3 * D // 4].mean()
    return 16 * (C1 + C2 - Xc), r, D


if __name__ == "__main__":
    dev = {}
    for L in (10, 12, 14):
        c, r, D = run(L); dev[L] = abs(c / (-2 / L) - 1)
        print(f"L={L} D={D} coincident part of xyxy = {c:+.4f} (units of 1/16), -2/L = {-2 / L:+.4f}, relative deviation {dev[L]:.3f}, gap ratio {r:.3f}")
        assert r > 0.5
    assert max(dev.values()) < 0.10, dev
    # the second criterion set before the first run (deviation smaller at L=14 than at L=10) is not met:
    # the deviations are below 1% at every size and show no trend
    print("deviation smaller at L=14 than at L=10:", dev[14] < dev[10])
    print("U(1) control: first criterion met (deviation below 10% at every size); second criterion not met (no trend)")
