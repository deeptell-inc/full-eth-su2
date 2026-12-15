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


def leading(string, sigma=0.5):
    """closed-form large-L expansion at t=0: (free value, coefficient of 1/L) of K4 for a Cartesian string.

    M  = tau1(a1..an) - D/L,  D = sum_{i<k} tau1(a1 .. [a_i,a_k] .. (a_k removed) .. an)   (any order n)
    C1 = k2^2 d12 d34 + O(1/L^2)
    C2 = k2^2 d23 d14 + (1/k2) sum_c tau1(a2 a3 S^c) tau1([a1,S^c] a4) / L
    """
    S = dict(zip("xyz", spin(sigma)))
    tau1 = lambda *ops: np.trace(functools.reduce(np.matmul, ops)) / len(S["z"])
    com = lambda a, b: a @ b - b @ a
    a = [S[c] for c in string]
    D = sum(tau1(*(a[:i] + [com(a[i], a[k])] + a[i + 1:k] + a[k + 1:])) for k in range(len(a)) for i in range(k))
    if len(a) != 4:
        return tau1(*a).real, -D.real
    k2 = sigma * (sigma + 1) / 3
    c2 = sum(tau1(a[1], a[2], c) * tau1(com(a[0], c), a[3]) for c in S.values()) / k2
    return (tau1(*a) - tau1(a[0], a[1]) * tau1(a[2], a[3]) - tau1(a[0], a[3]) * tau1(a[1], a[2])).real, (-D - c2).real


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
    # closed-form 1/L coefficients (leading) against the exact evaluation, on-site spins 1/2, 1, 3/2
    for sigma in (0.5, 1, 1.5):
        k2 = sigma * (sigma + 1) / 3
        for name, frac in (("xzxz", 1.5), ("xxzz", -0.5), ("xzzx", -1.0), ("zzzz", 0.0)):
            free, c = leading(name, sigma)
            assert abs(c - frac * k2) < 1e-12, (sigma, name, c)       # sigma(sigma+1)/L times 1/2, -1/6, -1/3, 0
            for s0 in (1, 3):
                L = 3000
                M, C1, C2 = theory(L, s0, name, sigma)
                assert abs((M - C1 - C2 - free) * L - c) < 0.02 * k2, (sigma, name, s0, (M - C1 - C2 - free) * L, c)
    # spin 1/2, zzzz: K4 = -1/16 + s(s+1)/(2 L^2) - s(s+1)(3s^2+3s-1)/(3 L^4), exact at every L
    for L, s0 in ((6, 1), (12, 3), (18, 3), (40, 5)):
        M, C1, C2 = theory(L, s0, "zzzz"); c = s0 * (s0 + 1)
        assert abs(M - C1 - C2 - (-1 / 16 + c / (2 * L ** 2) - c * (3 * c - 1) / (3 * L ** 4))) < 1e-12
    # sixth-order moment: same rule
    L, s0, name, sigma = 3000, 2, "xzyxzy", 1
    blk = sum(w * two_spin(Sr, sigma)[2][s0].conj().T @ functools.reduce(np.matmul, [two_spin(Sr, sigma)[0][i] - two_spin(Sr, sigma)[1][i] / L for i in ("xyz".index(c) for c in name)]) @ two_spin(Sr, sigma)[2][s0] for Sr, w in weights(L, s0, sigma).items())
    free, c = leading(name, sigma)
    assert abs((np.trace(blk).real / (2 * s0 + 1) - free) * L - c) < 5e-3 and abs(c) > 0.1, (np.trace(blk).real / (2 * s0 + 1), free, c)
    # the two inputs: weights (2S_r+1)[1 - S_r(S_r+1)/(2 L k2)] and vanishing of rank>0 blocks at weights 2S_r+1
    for sigma in (1, 1.5):
        L, s0 = 4001, 3 if sigma == 1 else 2.5
        w = weights(L, s0, sigma); k2 = sigma * (sigma + 1) / 3
        (S1, w1), (S2, w2) = list(w.items())[0], list(w.items())[-1]
        assert abs(((w2 / (2 * S2 + 1)) / (w1 / (2 * S1 + 1)) - 1) * 2 * L * k2 / (S1 * (S1 + 1) - S2 * (S2 + 1)) - 1) < 5e-3
        Sj, _, _ = two_spin(S1, sigma)
        blk = sum((2 * Sr + 1) * two_spin(Sr, sigma)[2][s0].conj().T @ (two_spin(Sr, sigma)[0][2] @ two_spin(Sr, sigma)[0][2] + two_spin(Sr, sigma)[0][0]) @ two_spin(Sr, sigma)[2][s0] for Sr in w) / ((2 * s0 + 1) * (2 * sigma + 1))
        assert np.allclose(blk, k2 * np.eye(len(blk)), atol=1e-9)
    print("closed-form 1/L coefficients verified")
    for name in ("zzzz", "xxzz", "xzxz", "xzzx"):      # spin-1 values in units of k2^2 = 4/9, approaching the free ones
        print("spin 1 s0=2", name, " ".join(f"L={L}: K4={(lambda r: (r[0]-r[1]-r[2])*9/4)(theory(L, 2, name, 1)):+.4f}" for L in (10, 40, 160)))
    for name in ("zzzz", "xxzz", "xzxz", "xzzx"):
        M, C1, C2 = theory(18, 3, name)
        print(f"L=18 s0=3 {name}: M={16*M:+.4f} P={16*(C1+C2):+.4f} K4={16*(M-C1-C2):+.4f}")
    # equal-time product part of xzxz (units of 1/16): no term x/L^2, x = s0(s0+1)
    for L in (12, 16, 18, 40, 100, 400, 1000):
        for s in (1, 2, 3, 4, 5):
            x = s * (s + 1); assert abs(16 * sum(theory(L, s, "xzxz")[1:]) - (-2 * (L - 2) / L**2 + 32 / 15 * x * (x - 2) / L**4)) < 1e-14, (L, s)
    print("closed form of P_xzxz(0) verified")
    # typical spin s0 = sqrt(L)/2: corrections stay O(1/L), coefficients differ from the fixed-s0 ones (6, -2, -4, 0)
    for L in (400, 3600):
        s = round(L ** 0.5 / 2)
        for name, free, c in (("zzzz", -1, 0), ("xzxz", -1, 6), ("xxzz", 0, -2), ("xzzx", 0, -4)):
            M, C1, C2 = theory(L, s, name); v = L * (16 * (M - C1 - C2) - free)
            assert 1.5 < abs(v) < 7 and abs(v - c) > 0.3, (L, name, v)
    print("corrections at typical spin are of order 1/L")
