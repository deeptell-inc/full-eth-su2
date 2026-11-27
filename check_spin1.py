"""Spin-1 validation: recoupling formula against the full 3^L space (L=6), all four strings."""
import sys

import numpy as np

import eth_su2_k4_big as big
import spin1
from eth_su2_k4_s0 import blocks_all
from mixed import STRINGS, brute, combine

L, times = int(sys.argv[1]) if len(sys.argv) > 1 else 6, [0.0, 0.7, 1.6]
with np.errstate(all="ignore"):
    d = big.k4(*blocks_all(L, spin1.blocks), times, smax=6, dmin=1)
for s0 in (1, 2, 3):
    with np.errstate(all="ignore"):
        ref = brute(L, s0, times, full_space=spin1.full_space)
    worst = max(max(np.abs(combine(d, s0, n, k) - ref[n][i]).max() for i, k in enumerate(("T", "K4", "X12"))) for n in STRINGS)
    iso = combine(d, s0, "zzzz", "T") - sum(combine(d, s0, n, "T") for n in ("xxzz", "xzxz", "xzzx"))
    print(f"spin-1 L={L} s0={s0} (D0={int(d[f's{s0}_D0'])}): max |reduced formula - full-space| over M, K4, crossing, 4 strings = {worst:.2e}; isotropy {np.abs(iso).max():.1e}; M_zzzz(0)={combine(d, s0, 'zzzz', 'T')[0].real:.4f}")
