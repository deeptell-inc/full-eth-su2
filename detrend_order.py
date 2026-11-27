"""Sensitivity of the detrended covariance to the order of the polynomial removed from u_alpha(E).

For the zzzz sums in the sector S^z = 1 with s0 = 2 (the quantity whose exponent is quoted in the paper),
recompute sum_p (cov1r + cov2r) with polynomials of order 1, 3 and 5; order 3 must reproduce the stored files.
L = 18 uses the saved blocks (blocks_L18_m1.npz), smaller sizes are diagonalised again.

Usage: python detrend_order.py 12 14 16 18   -> detrend_order.json
"""
import itertools
import json
import os
import sys

import numpy as np

import eth_su2_k4_big as big

S0, ORDERS = 2, (1, 3, 5)


def covariance(En, blk, times, order):
    def detr(u, e):
        fit = lambda y: np.polyval(np.polyfit(e, y, order), e)
        return u - fit(u.real) - 1j * fit(u.imag)
    spins = sorted(En); en = {a: En[a] - En[a].mean() for a in spins}; D0 = len(En[S0])
    paths = [p for p in itertools.product(*[range(S0 - 2, S0 + 3)] * 3) if all(v in En for v in p) and all(abs(x - y) <= 1 for x, y in zip((S0,) + p, p + (S0,)))]
    out = []
    for t in times:
        ph = {a: np.exp(1j * t * En[a]) for a in spins}
        u = {}
        def U(a, b):
            if (a, b) not in u:
                u[a, b] = ph[a] * ((blk(a, b) ** 2) @ ph[b].conj())
            return u[a, b]
        tot = 0.0
        for s1, s2, s3 in paths:
            if s2 == S0:
                tot += (detr(U(S0, s1), en[S0]) * detr(U(S0, s3), en[S0])).mean()
            if s1 == s3:
                tot += len(En[s1]) / D0 * (detr(U(s1, S0).conj(), en[s1]) * detr(U(s1, s2).conj(), en[s1])).mean()
        out.append(tot)
    return np.array(out)


if __name__ == "__main__":
    res = {}
    for L in map(int, sys.argv[1:]):
        ref = np.load(f"k4big_L{L}_m1_J2_0.6_0.9.npz"); times = ref["times"]
        with np.errstate(all="ignore"):
            if L >= 18:
                z = np.load(f"blocks_L{L}_m1.npz"); En = {int(k[1:]): z[k] for k in z.files if k[0] == "E"}; cache = {}
                def blk(a, b):
                    key = (a, b) if f"A{a}_{b}" in z.files else (b, a)
                    if key not in cache:
                        cache.clear(); cache[key] = z[f"A{key[0]}_{key[1]}"]      # one block in memory at a time
                    return cache[key] if key == (a, b) else cache[key].T
            else:
                En, A = big.blocks(L, 1); blk = lambda a, b: A[a, b] if (a, b) in A else A[b, a].T
            g2 = float(ref[f"s{S0}_g2"]); rec = {"D0": len(En[S0])}
            for o in ORDERS:
                c = covariance(En, blk, times, o); rec[str(o)] = float(np.abs(c).max() / g2 ** 2)
                if o == 3:
                    stored = (ref[f"s{S0}_cov1r"] + ref[f"s{S0}_cov2r"]).sum(0)
                    assert np.abs(c - stored).max() < 1e-9 * np.abs(stored).max(), "order 3 does not reproduce the stored file"
        res[str(L)] = rec; big.log(f"L={L} {rec}")
    Ls = sorted(res, key=int); D = [res[L]["D0"] for L in Ls]
    res["exponent"] = {str(o): float(-np.polyfit(np.log(D), np.log([res[L][str(o)] for L in Ls]), 1)[0]) for o in ORDERS}
    json.dump(res, open("detrend_order.json", "w"), indent=1); print(res["exponent"])
