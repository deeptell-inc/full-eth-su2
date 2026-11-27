"""Full-ETH tests at t=0 (crossing suppression, cactus factorization; Pappalardi et al.
PRL 2025, Eqs. 5, 6, 14) resolved by total spin s in an SU(2)-symmetric chain.

H = sum_i J1 S_i.S_{i+1} + sum_i J2(i) S_i.S_{i+2}, open chain, J2 differs on even/odd
sublattices so reflection is broken for even L (no spatial symmetry left to resolve).
Each S^z=m sector is diagonalised on its own. Only |A_ij|^2 enters the t=0 tests, so
eigenvector signs never matter and no Clebsch-Gordan table is needed: within a spin
path (s -> s+nu) at fixed m the CG factor is a constant and cancels in the ratio r.

Usage: python eth_su2_pilot.py L [J2a J2b]     (self-check at L=8 always runs first)
"""
import json
import sys
import time

import numpy as np

import models

LAM = 0.01370  # H + LAM*S^2 is diagonalised: splits accidental degeneracies between spins


def build(L, m, J2a, J2b):
    nup = L // 2 + m
    states = np.array([b for b in range(1 << L) if bin(b).count("1") == nup])
    n = len(states)
    look = np.full(1 << L, -1)
    look[states] = np.arange(n)
    ar = np.arange(n)

    def swap(i, j):  # permutation operator P_ij, as the column index of each row's 1
        differ = ((states >> i) ^ (states >> j)) & 1
        return look[np.where(differ, states ^ ((1 << i) | (1 << j)), states)]

    H = np.zeros((n, n))
    S2 = np.eye(n) * 0.75 * L
    Jm = models.Jmatrix(L)
    for i in range(L):
        for j in range(i + 1, L):
            perm = swap(i, j)
            S2[ar, perm] += 1.0  # 2 S_i.S_j = P_ij - 1/2
            S2[ar, ar] -= 0.5
            if models.MODEL == "chain":
                J = 1.0 if j == i + 1 else ((J2a if i % 2 == 0 else J2b) if j == i + 2 else 0.0)
            else:  # other models take their couplings from models.py; J2a, J2b are ignored
                J = Jm[i, j]
            if J:
                H[ar, perm] += 0.5 * J
                H[ar, ar] -= 0.25 * J
    j0 = models.site(L)  # always an even site: couplings differ by sublattice, so parity must not change with L
    sz = ((states >> j0) & 1) - 0.5                      # vector operator S^z_j
    dz = sz - (((states >> (j0 + 1)) & 1) - 0.5)         # vector operator S^z_j - S^z_{j+1}
    bond = -0.25 * np.eye(n)                             # scalar operator S_j.S_{j+1}
    bond[ar, swap(j0, j0 + 1)] += 0.5
    return H, S2, sz, bond, dz


def diag(H, S2):
    _, V = np.linalg.eigh(H + LAM * S2)
    s2 = np.einsum("ij,ij->j", V, S2 @ V)
    E = np.einsum("ij,ij->j", V, H @ V)
    s = np.rint((-1 + np.sqrt(1 + 4 * s2)) / 2).astype(int)
    assert np.abs(s2 - s * (s + 1)).max() < 1e-6, "eigenvectors are not spin eigenstates"
    return E, s, V


def gap_ratio(E):
    d = np.diff(np.sort(E))
    return float(np.mean(np.minimum(d[1:], d[:-1]) / np.maximum(d[1:], d[:-1]))) if len(d) > 2 else None


def analyse(Aeig, E, s):
    """Spin-path-resolved crossing and cactus sums of one operator in one m sector."""
    W = Aeig ** 2
    np.fill_diagonal(W, 0.0)
    smax = s.max() + 2
    onehot = np.zeros((len(s), smax + 1))
    onehot[np.arange(len(s)), s] = 1.0
    with np.errstate(all="ignore"):  # Accelerate BLAS raises spurious FP flags in matmul
        Gs, Xs = W @ onehot, (W ** 2) @ onehot       # sums over j resolved by s_j
    assert np.isfinite(Gs).all() and np.isfinite(Xs).all()
    out = {}
    for sv in np.unique(s):
        idx = np.where(s == sv)[0]
        idx = idx[np.argsort(E[idx])]
        D = len(idx)
        win = idx[D // 4: D - D // 4] if D >= 8 else idx  # central half in energy
        col = lambda M, nu, rows: M[rows, sv + nu] if sv + nu >= 0 else np.zeros(len(rows))
        rec = {"D": D, "gap_ratio": gap_ratio(E[idx]), "paths": {}}
        for n1 in (-1, 0, 1):
            g1 = col(Gs, n1, win)
            if g1.mean() < 1e-14:
                continue
            rec["paths"][f"cross{n1:+d}"] = float(col(Xs, n1, idx).mean())
            for n2 in (-1, 0, 1):
                g2 = col(Gs, n2, win)
                if n2 < n1 or g2.mean() < 1e-14:
                    continue
                xw = col(Xs, n1, win).mean() if n1 == n2 else 0.0
                cac = (g1 * g2).mean() - xw
                p = {"g1": float(g1.mean()), "g2": float(g2.mean()),
                     "r": float(cac / (g1.mean() * g2.mean())),
                     "xg2": float(xw / (g1.mean() * g2.mean()))}  # r-1 = var(G)/g^2 - xg2
                if n1 == n2 and len(win) >= 16:  # split r-1: smooth E-dependence vs erratic part
                    x = E[win] - E[win].mean()
                    res = g1 - np.polyval(np.polyfit(x, g1, 3), x)
                    p["resid"] = float(res.var() / g1.mean() ** 2)
                rec["paths"][f"{n1:+d}{n2:+d}"] = p
        # raw full-sector sums, for ensembles that mix m or s
        row, x = W[idx].sum(1), (W[idx] ** 2).sum(1)
        rec["raw"] = [float(row.sum()), float((row ** 2).sum() - x.sum()), float(x.sum())]
        if D >= 16:  # erratic part of the row sums after removing a cubic trend in E
            e = E[idx] - E[idx].mean()
            rec["raw_resid"] = float(((row - np.polyval(np.polyfit(e, row, 3), e)) ** 2).sum())
        out[int(sv)] = rec
    return out


def run(L, J2a, J2b, ops=("sz", "bond", "dz")):
    res = {"L": L, "J2": [J2a, J2b], "sectors": {}}
    for m in range(L // 2 + 1):
        H, S2, sz, bond, dz = build(L, m, J2a, J2b)
        E, s, V = diag(H, S2)
        gaps = np.diff(np.sort(E))
        sec = {"dim": len(E), "min_gap_over_mean": float(gaps.min() / gaps.mean()) if len(E) > 1 else None}
        if "dz" in ops:
            sec["dz"] = analyse(V.T @ (dz[:, None] * V), E, s)
        if "sz" in ops:
            sec["sz"] = analyse(V.T @ (sz[:, None] * V), E, s)
        if "bond" in ops and m == 0:  # scalar operator: m-independent, m=0 holds every multiplet
            sec["bond"] = analyse(V.T @ (bond @ V), E, s)
        res["sectors"][m] = sec
    return res


def ensembles(res, op="sz"):
    """Unresolved ensembles from the raw sums: full trace, and fixed s averaged over m."""
    tot = np.zeros(3)
    Dtot = 0
    per_s = {}
    for m, sec in res["sectors"].items():
        w = 1 if int(m) == 0 else 2  # +m and -m give identical even-order sums
        if op not in sec:
            continue
        for sv, rec in sec[op].items():
            raw = np.array(rec["raw"])
            tot += w * raw
            Dtot += w * rec["D"]
            a = per_s.setdefault(int(sv), [np.zeros(3), 0])
            a[0] += w * raw
            a[1] += w * rec["D"]
    f = lambda raw, D: {"k2": raw[0] / D, "r": (raw[1] / D) / (raw[0] / D) ** 2, "crossing": raw[2] / D, "D": D}
    return {"full_trace": f(tot, Dtot), "fixed_s_all_m": {sv: f(*a) for sv, a in sorted(per_s.items())}}


def selfcheck():
    """L=8: sector sums vs brute-force full Hilbert space, and a Wigner-Eckart ratio."""
    L, J2a, J2b = 8, 0.6, 0.9
    res = run(L, J2a, J2b, ops=("sz",))
    ens = ensembles(res)["full_trace"]
    # brute force: all 2^L states, S^z added with a generic weight to label m
    dim = 1 << L
    H, S2, Sz = np.zeros((dim, dim)), np.zeros((dim, dim)), np.zeros(dim)
    off = 0
    blocks = []
    for m in range(-L // 2, L // 2 + 1):
        h, s2, sz, _, _ = build(L, m, J2a, J2b)
        blocks.append((off, h, s2, sz, m))
        off += len(sz)
    A = np.zeros(dim)
    for o, h, s2, sz, m in blocks:
        sl = slice(o, o + len(sz))
        H[sl, sl], S2[sl, sl], A[sl], Sz[sl] = h, s2, sz, m
    _, V = np.linalg.eigh(H + LAM * S2 + np.diag(0.7310 * Sz))
    W = (V.T @ (A[:, None] * V)) ** 2
    np.fill_diagonal(W, 0)
    row = W.sum(1)
    k2, cross = row.mean(), (W ** 2).sum() / dim
    r = ((row ** 2).mean() - cross) / k2 ** 2
    assert Dtot_ok(ens["D"], dim) and abs(ens["k2"] - k2) < 1e-10 and abs(ens["r"] - r) < 1e-9 \
        and abs(ens["crossing"] - cross) < 1e-10, (ens, k2, r, cross)
    # Wigner-Eckart: for Delta s = 0, |<s m|S^z|s m>|^2 is proportional to m^2, so the
    # path sums g(0) and crossing(0) at m=2 are 4x and 16x those at m=1 for every s >= 2.
    for sv in (2, 3):
        a, b = res["sectors"][1]["sz"][sv], res["sectors"][2]["sz"][sv]
        assert abs(b["paths"]["+0+0"]["g1"] / a["paths"]["+0+0"]["g1"] - 4) < 1e-8
        assert abs(b["paths"]["cross+0"] / a["paths"]["cross+0"] - 16) < 1e-8
        assert abs(b["paths"]["+0+0"]["r"] - a["paths"]["+0+0"]["r"]) < 1e-8  # r is CG-free
    print("selfcheck ok: brute-force L=8 and Wigner-Eckart ratios agree")


def Dtot_ok(a, b):
    return a == b


if __name__ == "__main__":
    selfcheck()
    L = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    J2a, J2b = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.6, 0.9)
    t0 = time.time()
    res = run(L, J2a, J2b)
    res["ensembles"] = {op: ensembles(res, op) for op in ("sz", "bond", "dz")}
    res["seconds"] = time.time() - t0
    name = f"pilot_L{L}_J2_{J2a}_{J2b}.json" if models.MODEL == "chain" else f"pilot_L{L}_{models.tag()}.json"
    json.dump(res, open(name, "w"), indent=1)
    print(f"L={L} done in {res['seconds']:.0f}s -> {name}")
