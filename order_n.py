"""Order-n checks behind the arbitrary-order section (run: python order_n.py).

1. For the exact projection E onto a block-diagonal algebra (here: diagonal matrices), the trace of the
   operator-valued free cumulant kappa_6 equals the cycle sum over six distinct indices plus sums with
   crossing coincidences only: non-crossing coincidence patterns do not appear.
2. At equal times, with E the sector average of kin.py, the operator-valued cumulants of order 4 and 6
   converge at large L to the free cumulants of the single-site algebra.
"""
import functools, itertools
import numpy as np
from kin import two_spin, weights, spin, leading


def make(L, sigma):
    cache = functools.lru_cache(None)
    one = lambda Sr: np.eye(two_spin(Sr, sigma)[0][0].shape[0])
    def E(op):                                   # operator family Sr -> matrix  =>  block family s -> matrix
        return cache(lambda s: sum(w * two_spin(Sr, sigma)[2][s].conj().T @ op(Sr) @ two_spin(Sr, sigma)[2][s] for Sr, w in weights(L, s, sigma).items()))
    def lift(b):
        return cache(lambda Sr: sum(U @ b(float(s)) @ U.conj().T for s, U in two_spin(Sr, sigma)[2].items()))
    def mul(*fs):
        return cache(lambda Sr: functools.reduce(np.matmul, [f(Sr) for f in fs]))
    def kappa(xs):                               # block family
        m = len(xs); terms = []
        for r in range(1, m):
            for rest in itertools.combinations(range(1, m), r - 1):
                idx = (0,) + rest + (m,)
                args = [mul(xs[a], lift(E(mul(*xs[a + 1:b])))) if b > a + 1 else xs[a] for a, b in zip(idx[:-1], idx[1:])]
                terms.append(kappa(args))
        top = E(mul(*xs))
        return cache(lambda s: top(s) - sum(t(s) for t in terms))
    A = lambda a: cache(lambda Sr: two_spin(Sr, sigma)[0][a] - two_spin(Sr, sigma)[1][a] / L)
    return kappa, A

def free(string, sigma):                         # scalar free cumulant of the single-site algebra
    S = dict(zip("xyz", spin(sigma))); d = len(S["z"])
    def kap(xs):
        m = len(xs); val = np.trace(functools.reduce(np.matmul, xs)) / d
        for r in range(1, m):
            for rest in itertools.combinations(range(1, m), r - 1):
                idx = (0,) + rest + (m,)
                args = [xs[a] * (np.trace(functools.reduce(np.matmul, xs[a + 1:b])) / d) if b > a + 1 else xs[a] for a, b in zip(idx[:-1], idx[1:])]
                val = val - kap(args)
        return val
    return kap([S[c] for c in string]).real


def crossing_only():
    n, N, reps = 6, 6, 150
    rng = np.random.default_rng(0)
    E = lambda X: np.diag(np.diag(X))

    def kappa(xs):
        k = E(np.linalg.multi_dot(xs) if len(xs) > 1 else xs[0])
        m = len(xs)
        for r in range(1, m):                                  # first block {0 = i1 < ... < ir}, r < m elements
            for rest in itertools.combinations(range(1, m), r - 1):
                idx = (0,) + rest + (m,)
                args = []
                for a, b in zip(idx[:-1], idx[1:]):
                    gap = xs[a + 1:b]
                    g = E(np.linalg.multi_dot(gap) if len(gap) > 1 else gap[0]) if gap else np.eye(N)
                    args.append(xs[a] @ g)
                k = k - kappa(args)
        return k
    def canon(t):
        d = {}; return tuple(d.setdefault(v, len(d)) for v in t)
    def crossing(pat):
        blocks = {}
        for i, b in enumerate(pat): blocks.setdefault(b, []).append(i)
        bl = list(blocks.values())
        return any(a < c < b < d for x, y in itertools.permutations(bl, 2) for a in x for b in x for c in y for d in y)
    tuples = np.array(list(itertools.product(range(N), repeat=n)))
    ok = np.all(tuples != np.roll(tuples, -1, axis=1), axis=1); tuples = tuples[ok]
    pats = [canon(t) for t in tuples]; names = sorted(set(pats)); col = np.array([names.index(p) for p in pats])
    rows, ys = [], []
    for _ in range(reps):
        As = []
        for _ in range(n):                                    # six different operators: coefficients are then unique
            A = rng.normal(size=(N, N)); A = A + A.T; np.fill_diagonal(A, 0); As.append(A)
        w = np.prod([As[i][tuples[:, i], tuples[:, (i + 1) % n]] for i in range(n)], axis=0)
        sums = np.bincount(col, weights=w, minlength=len(names))
        rows.append(sums); ys.append(np.trace(kappa(As)))
    X = np.array(rows); y = np.array(ys)
    dist = names.index(tuple(range(n)))
    cr = [i for i, p in enumerate(names) if crossing(p)]
    nc = [i for i, p in enumerate(names) if not crossing(p) and i != dist]
    c, res, *_ = np.linalg.lstsq(X[:, cr], y - X[:, dist], rcond=None)
    full = np.linalg.lstsq(X, y, rcond=None)[0]
    assert abs(full[dist] - 1) < 1e-9 and abs(full[nc]).max() < 1e-9, (full[dist], abs(full[nc]).max())
    assert abs(X[:, cr] @ c - (y - X[:, dist])).max() < 1e-8 * abs(y).max()
    assert (len(names), len(cr), len(nc)) == (41, 26, 14) and reps == 150 and N == 6     # numbers printed in the paper
    return len(names), len(cr), len(nc), np.round(c, 6)


if __name__ == "__main__":
    print("patterns %d, crossing %d, non-crossing %d: kappa_6 = distinct sum + crossing sums only; crossing coefficients %s" % crossing_only())
    for sigma, s0 in ((0.5, 2.0), (1, 2.0)):
        for name in ("zzzz", "xzxz", "zzzzzz", "xzxzxz", "xxzzyy", "xyzxyz"):
            f, dev = free(name, sigma), []
            for L in (200, 800):
                kappa, A = make(L, sigma)
                dev.append(L * (np.trace(kappa([A("xyz".index(c)) for c in name])(s0)).real / (2 * s0 + 1) - f))
            assert abs(dev[1]) < 1.2 and abs(dev[1] - dev[0]) < 0.05, (sigma, name, dev)      # deviation is O(1/L)
            if len(name) == 4:
                assert abs(f - leading(name, sigma)[0]) < 1e-12 and abs(dev[1] - leading(name, sigma)[1]) < 0.01
            print(f"sigma={sigma} {name}: free cumulant {f:+.6f}, L*(deviation) at L=200, 800: {dev[0]:+.4f} {dev[1]:+.4f}")
