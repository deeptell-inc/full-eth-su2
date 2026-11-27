"""Coupling matrices of the SU(2)-symmetric models. Select with the environment variable MODEL.

chain  (default): open J1-J2 chain, J1=1, J2 = J2A on bonds (i,i+2) with i even, J2B with i odd
                  (set J2=0,0 for the integrable control).
ladder          : open two-leg ladder, site = 2*rung + leg; rung 1.0, leg-0 bonds 0.8, leg-1 bonds 1.2,
                  one diagonal (x,0)-(x+1,1) 0.5. NOTE: exchanging the legs maps this onto the J1-J2 chain
                  with other couplings (J1 = 1.0/0.5 alternating, J2 = 1.2/0.8); same lattice, not a new one.
xladder         : the same with the second diagonal (x,1)-(x+1,0) 0.3. Site degree 5; a different graph.
                  No spatial symmetry is left in either.
"""
import os

import numpy as np

MODEL = os.environ.get("MODEL", "chain")
J2A, J2B = map(float, os.environ.get("J2", "0.6,0.9").split(","))


def Jmatrix(L):
    """upper-triangular matrix of couplings J_ik, i<k, of H = sum J_ik S_i.S_k"""
    J = np.zeros((L, L))
    if MODEL == "chain":
        for i in range(L - 1):
            J[i, i + 1] = 1.0
        for i in range(L - 2):
            J[i, i + 2] = J2A if i % 2 == 0 else J2B
    elif MODEL == "ladder":
        s = lambda x, leg: 2 * x + leg
        for x in range(L // 2):
            J[s(x, 0), s(x, 1)] = 1.0
        for x in range(L // 2 - 1):
            J[s(x, 0), s(x + 1, 0)] = 0.8
            J[s(x, 1), s(x + 1, 1)] = 1.2
            J[s(x, 0), s(x + 1, 1)] = 0.5
    elif MODEL == "xladder":  # both diagonals: not isomorphic to the J1-J2 chain (site degree 5)
        s = lambda x, leg: 2 * x + leg
        for x in range(L // 2):
            J[s(x, 0), s(x, 1)] = 1.0
        for x in range(L // 2 - 1):
            J[s(x, 0), s(x + 1, 0)] = 0.8
            J[s(x, 1), s(x + 1, 1)] = 1.2
            J[s(x, 0), s(x + 1, 1)] = 0.5
            J[s(x, 1), s(x + 1, 0)] = 0.3
    else:
        raise ValueError(MODEL)
    return J


def site(L):
    """site of the probe operator: an even site near the middle (chain), leg 0 of the middle rung (ladder)"""
    return 2 * (L // 4)


def tag():
    return f"J2_{J2A}_{J2B}" if MODEL == "chain" else MODEL


def kappa(L):
    return Jmatrix(L).sum() / (L * (L - 1))


def Jsite(L):
    J = Jmatrix(L)
    return float((J + J.T)[site(L)].sum())
