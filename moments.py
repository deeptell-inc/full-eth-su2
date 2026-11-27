"""Path-resolved weights and mean energy change of S^z_j transitions s0 -> s0+nu (sector m).

g_nu  = (1/D0) sum_{i in s0, j in s0+nu} |A_ij|^2            (spectral weight of the step)
mu_nu = sum |A_ij|^2 (E_j - E_i) / sum |A_ij|^2              (mean energy change), with H and
        with H' = H - kappa S^2 (rotor term removed; kappa*[C(s0+nu)-C(s0)] subtracted exactly)
Usage: python moments.py L m
"""
import json
import sys

import numpy as np

from eth_su2_k4 import sector
from models import kappa

L, m = int(sys.argv[1]), int(sys.argv[2])
E, s, A = sector(L, m, 0.6, 0.9)
W = A ** 2
out = {}
for s0 in range(max(m, 1), 7):
    i = np.where(s == s0)[0]
    if len(i) < 50:
        continue
    rec = {"D0": len(i)}
    for nu in (-1, 0, 1):
        j = np.where(s == s0 + nu)[0]
        if len(j) == 0:
            continue
        w = W[np.ix_(i, j)]
        g = w.sum() / len(i)
        if g < 1e-12:
            continue
        mu = (w * (E[j][None, :] - E[i][:, None])).sum() / w.sum()
        rot = kappa(L) * ((s0 + nu) * (s0 + nu + 1) - s0 * (s0 + 1))
        rec[str(nu)] = {"g": float(g), "mu_H": float(mu), "mu_Hp": float(mu - rot), "D1": len(j)}
    out[s0] = rec
json.dump(out, open(f"moments_L{L}_m{m}.json", "w"), indent=1)
for s0, rec in out.items():
    print(f"L={L} m={m} s0={s0} D0={rec['D0']:5d} | " + "  ".join(
        f"nu={nu:+d}: g={rec[str(nu)]['g']:.4f} mu_H={rec[str(nu)]['mu_H']:+.4f} mu_H'={rec[str(nu)]['mu_Hp']:+.4f}" for nu in (-1, 0, 1) if str(nu) in rec))
