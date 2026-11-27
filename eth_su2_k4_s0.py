"""Blocks for all spins including s=0, so that paths through s=0 (needed for s0 = 1, 2) exist.

s=0 multiplets live only in the S^z=0 sector. Its eigenvectors carry signs unrelated to
those of the S^z=1 sector, so the s=1 multiplets must be put in one sign convention first:
the block between s=1 and s=2 exists in both sectors and equals tau1_a * tau2_b * |.| up to
a constant, so the leading singular vectors of the elementwise product give the signs.
The (0,1) block is stored as the S^z=0 matrix elements with the s=1 signs fixed (mixed.py
divides by the S^z=0 Clebsch-Gordan coefficient for steps touching s=0).

Usage: python eth_su2_k4_s0.py L [t1 t2 ...]
"""
import sys

import numpy as np

import eth_su2_k4_big as big


def blocks_all(L, blocks=None):
    blocks = blocks or big.blocks      # any function (L, m) -> (energies by spin, operator blocks)
    En0, A0 = blocks(L, 0)
    En, A = blocks(L, 1)
    assert np.allclose(En0[1], En[1], atol=1e-8) and np.allclose(En0[2], En[2], atol=1e-8), "multiplets do not match"
    Q = A[1, 2] * A0[1, 2]
    U, _, Vt = np.linalg.svd(Q, full_matrices=False)
    t1, t2 = np.sign(U[:, 0]), np.sign(Vt[0])
    big_enough = np.abs(Q) > 1e-3 * np.abs(Q).max()
    agree = (np.sign(Q) == np.outer(t1, t2))[big_enough].mean()
    assert max(agree, 1 - agree) > 0.999, f"sign pattern is not rank one ({agree})"
    A[0, 1] = A0[0, 1] * t1[None, :]
    A[0, 0] = np.zeros((len(En0[0]),) * 2)
    En[0] = En0[0]
    return En, A


if __name__ == "__main__":
    L = int(sys.argv[1])
    times = [float(x) for x in sys.argv[2:]] or [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    with np.errstate(all="ignore"):
        res = big.k4(*blocks_all(L), times)
    name = f"k4all_L{L}_{big.models.tag()}.npz"
    np.savez(name, **res)
    big.log(f"saved {name}")
