"""t=0 values of the mixed-component 4-point sums in the ETH limit: pure group theory.

Site j (spin 1/2) and the other L-1 spins (total spin S_r) form a two-spin problem:
S_j and S_tot = S_j + S_r conserve S_r, so every sector trace over total spin s is a
weighted sum over S_r = s +- 1/2 of traces on C^2 (x) C^(2 S_r + 1), with weights
N_{L-1}(S_r) = number of spin-S_r multiplets of L-1 spins 1/2.

ETH input (the only non-kinematic assumption): inside every energy multiplet the
multiplet-diagonal block of an operator equals its spin-sector average. Then
  * the multiplet-diagonal part of S_j is S_tot / L, so  A~ = S_j - S_tot / L
  * E_s[O] = sum_{S_r} w_s(S_r) [O]_{S_r, s}   is the (2s+1)-dim block of O
and the operator-valued moment-cumulant formula at fourth order reads
  M = K4 + tau(E[a1 a2] E[a3 a4]) + tau(E[a1 E[a2 a3] a4])
(the two non-crossing pairings; "product part" P is the sum of the last two terms).
"""
import functools
import numpy as np


def spin(S):
    """S^x, S^y, S^z for spin S, basis m = S, S-1, ..., -S"""
    m = np.arange(S, -S - 1, -1)
    sp = np.diag(np.sqrt(S * (S + 1) - m[1:] * (m[1:] + 1)), 1)
    return (sp + sp.T) / 2, (sp - sp.T) / 2j, np.diag(m)


@functools.lru_cache(None)
def multiplets(n, two_sigma):
    """exact number of spin-S multiplets of n spins sigma, as {2S: count}"""
    c = [1]                                            # c[k] = number of states with sum(m) = k/1 - n sigma
    for _ in range(n):
        c = [sum(c[k - d] for d in range(two_sigma + 1) if 0 <= k - d < len(c)) for k in range(len(c) + two_sigma)]
    top = n * two_sigma
    return {2 * M - top: c[M] - (c[M + 1] if M < top else 0) for M in range((top + 1) // 2, top + 1)}


def weights(L, s, sigma=0.5):
    """w_s(S_r) for S_r = |s-sigma| .. s+sigma, normalised to 1 (closed form below for sigma = 1/2).

    N_n(S) = C(n, n/2-S) - C(n, n/2-S-1) gives N(s+1/2)/N(s-1/2) = (s+1)(L-2s) / (s(L+2s+2))
    for n = L-1; the closed form avoids cancellation at large L.
    """
    if sigma != 0.5:
        N = multiplets(L - 1, round(2 * sigma))
        w = {k / 2: N[k] for k in range(round(2 * abs(s - sigma)), round(2 * (s + sigma)) + 1, 2) if N.get(k)}
        tot = sum(w.values())
        return {Sr: v / tot for Sr, v in w.items()}     # exact integer ratio -> float
    if s == 0:
        return {0.5: 1.0}
    ratio = (s + 1) * (L - 2 * s) / (s * (L + 2 * s + 2))
    return {s - 0.5: 1 / (1 + ratio), s + 0.5: ratio / (1 + ratio)}


@functools.lru_cache(None)
def two_spin(Sr, sigma=0.5):
    """operators on C^(2 sigma+1) (x) C^(2Sr+1) and isometries onto the total-spin irreps"""
    sj, sr = spin(sigma), spin(Sr)
    d = int(round(2 * Sr + 1))
    Sj = [np.kron(a, np.eye(d)) for a in sj]
    St = [np.kron(a, np.eye(d)) + np.kron(np.eye(len(a)), b) for a, b in zip(sj, sr)]
    U = {}
    for s in np.arange(abs(Sr - sigma), Sr + sigma + 0.5):
        # highest-weight vector: S_tot^z = s and S_tot^+ v = 0, then lower with S^-
        sp, sm = St[0] + 1j * St[1], St[0] - 1j * St[1]
        cas = sum(a @ a for a in St)
        w, V = np.linalg.eigh(cas + 1e-3 * St[2].real)   # split m inside the Casimir eigenspaces
        tgt = s * (s + 1) + 1e-3 * s
        v = V[:, np.argmin(abs(w - tgt))]
        cols = [v]
        for m in np.arange(s, -s, -1):
            v = sm @ v / np.sqrt(s * (s + 1) - m * (m - 1))
            cols.append(v)
        U[s] = np.array(cols).T                          # columns |s, m>, m = s..-s
    return Sj, St, U


def theory(L, s0, string, sigma=0.5):
    """M, C1 = tau(E[a1a2]E[a3a4]), C2 = tau(E[a1 E[a2a3] a4]) at t=0 for a Cartesian string like 'xzxz'"""
    ax = {"x": 0, "y": 1, "z": 2}
    idx = [ax[c] for c in string]

    def A(Sr, a):
        Sj, St, _ = two_spin(Sr, sigma)
        return Sj[a] - St[a] / L

    def E(s, op):
        """block of an operator (given as a function Sr -> matrix) in the spin-s sector"""
        return sum(w * two_spin(Sr, sigma)[2][s].conj().T @ op(Sr) @ two_spin(Sr, sigma)[2][s] for Sr, w in weights(L, s, sigma).items())

    def lift(Sr, blocks):
        """block-diagonal operator sum_s U_s b_s U_s^dag on the two-spin space of S_r"""
        U = two_spin(Sr, sigma)[2]
        return sum(U[s] @ blocks(s) @ U[s].conj().T for s in U)

    tau = lambda X: np.trace(X).real / (2 * s0 + 1)
    a1, a2, a3, a4 = idx
    M = tau(E(s0, lambda Sr: A(Sr, a1) @ A(Sr, a2) @ A(Sr, a3) @ A(Sr, a4)))
    C1 = tau(E(s0, lambda Sr: A(Sr, a1) @ A(Sr, a2)) @ E(s0, lambda Sr: A(Sr, a3) @ A(Sr, a4)))
    inner = functools.lru_cache(None)(lambda s: E(s, lambda Sr: A(Sr, a2) @ A(Sr, a3)))
    C2 = tau(E(s0, lambda Sr: A(Sr, a1) @ lift(Sr, inner) @ A(Sr, a4)))
    return M, C1, C2


if __name__ == "__main__":
    # sanity: weights reproduce <S^z_j> = m/L, i.e. the multiplet-diagonal part of S_j is S_tot/L
    from math import comb
    for L, s in ((12, 3), (18, 1), (40, 5)):  # closed-form ratio against exact binomials
        n = L - 1; Nn = lambda S: comb(n, round(n / 2 - S)) - (comb(n, round(n / 2 - S) - 1) if n / 2 - S >= 1 else 0)
        assert abs(weights(L, s)[s + 0.5] / weights(L, s)[s - 0.5] - Nn(s + 0.5) / Nn(s - 0.5)) < 1e-12
    for L, s in ((12, 3), (18, 1), (400, 5), (10 ** 6, 7)):
        r = sum(w * (1 / (2 * s) if Sr < s else -1 / (2 * (s + 1))) for Sr, w in weights(L, s).items())
        assert abs(r - 1 / L) < 1e-12, (L, s, r)
    # spin 1: exact counts reproduce the closed form at sigma = 1/2, and <S^z_j> = m/L again
    for L, s in ((12, 3), (18, 1)):
        N = multiplets(L - 1, 1)
        assert abs(N[2 * s + 1] / N[2 * s - 1] - weights(L, s)[s + 0.5] / weights(L, s)[s - 0.5]) < 1e-12
    for L, s in ((10, 2), (60, 3)):
        Az = sum(w * (two_spin(Sr, 1)[2][float(s)].conj().T @ two_spin(Sr, 1)[0][2] @ two_spin(Sr, 1)[2][float(s)])[0, 0].real for Sr, w in weights(L, s, 1).items())
        assert abs(Az - s / L) < 1e-10, (L, s, Az)
    for name in ("zzzz", "xxzz", "xzxz", "xzzx"):      # spin-1 values in units of k2^2 = 4/9, approaching the free ones
        print("spin 1 s0=2", name, " ".join(f"L={L}: K4={(lambda r: (r[0]-r[1]-r[2])*9/4)(theory(L, 2, name, 1)):+.4f}" for L in (10, 40, 160)))
    for name in ("zzzz", "xxzz", "xzxz", "xzzx"):
        M, C1, C2 = theory(18, 3, name)
        print(f"L=18 s0=3 {name}: M={16*M:+.4f} P={16*(C1+C2):+.4f} K4={16*(M-C1-C2):+.4f}")
