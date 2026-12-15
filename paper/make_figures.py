"""Generate all figures of the manuscript from the result files in the parent directory.

Run from paper/:  python make_figures.py     (writes figures/fig*.pdf and figures/numbers.json)
"""
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA = os.path.join(ROOT, "data") if os.path.isdir(os.path.join(ROOT, "data")) else ROOT   # result files
sys.path.insert(0, ROOT)
np.seterr(all="ignore")
from kin import theory            # noqa: E402
from mixed import combine, path_weights  # noqa: E402

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                     "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 6.5, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "lines.linewidth": 1.0, "lines.markersize": 3.5,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "legend.frameon": False,
                     "xtick.direction": "in", "ytick.direction": "in"})
C = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
N16 = 1 / 16.0
NAMES = ("zzzz", "xzxz", "xxzz", "xzzx")
LAB = {"zzzz": r"$zzzz$", "xzxz": r"$xzxz$", "xxzz": r"$xxzz$", "xzzx": r"$xzzx$"}
ld = lambda pat: {int(re.search(r"L(\d+)", os.path.basename(f)).group(1)): np.load(f) for f in glob.glob(os.path.join(DATA, pat))}
BIG, ALL, CTRL = ld("k4big_L*_m1_J2_0.6_0.9.npz"), ld("k4all_L*_J2_0.6_0.9.npz"), ld("k4big_L*_m1_J2_0.0_0.0.npz")
FINE = ld("k4_L1[246]_m1_J2_0.6_0.9.npz")
DIM = {12: 792, 14: 3003, 16: 11440, 18: 43758}
NUM = {}


def kappa(L, J2a=0.6, J2b=0.9):  # rotor constant: sum of all couplings / (L(L-1))
    return ((L - 1) + sum(J2a if i % 2 == 0 else J2b for i in range(L - 2))) / (L * (L - 1))


def strip(d, s0, L):  # path-summed K4 for H - kappa S^2: remove the exact rotor phase of each path
    Cs = lambda s: s * (s + 1.0)
    p = d[f"s{s0}_paths"]; delta = Cs(s0) - Cs(p[:, 0]) + Cs(p[:, 1]) - Cs(p[:, 2])
    return (d[f"s{s0}_K4"] * np.exp(-1j * kappa(L) * delta[:, None] * d["times"][None, :])).sum(0)


def split(d, s0, name):
    w = path_weights(s0, d[f"s{s0}_paths"], name); g = lambda k: w @ d[f"s{s0}_{k}"]
    X = g("X12"); Vraw = g("cov1") + g("cov2")
    return (g("T") - g("K4")) + X - Vraw, g("cov1r") + g("cov2r"), X


def fourth_order(d, s0):  # max over strings and t in {0, 1} of detrended covariance and crossing
    ti = [0, int(np.argmin(abs(d["times"] - 1.0)))]
    return (max(np.abs(split(d, s0, n)[1][ti]).max() for n in NAMES) / N16,
            max(np.abs(split(d, s0, n)[2][ti]).max() for n in NAMES) / N16)


def dev(d, L, s0):
    out = 0
    for name in NAMES:
        M, C1, C2 = theory(L, s0, name)
        m, k, p = combine(d, s0, name, "T")[0].real, combine(d, s0, name, "K4")[0].real, split(d, s0, name)[0][0].real
        out = max(out, abs(m - M), abs(p - C1 - C2), abs(k - (M - C1 - C2)))
    return out / N16


# ---------------- Fig. 1: fourth-order tests and t=0 agreement ----------------
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5))
a = ax[0]
rows = {"chaotic": [], "integrable": []}
for lab, data, col in (("chaotic", {**BIG, **ALL}, C[0]), ("integrable", CTRL, C[1])):
    for s0, mk in ((1, "o"), (2, "s"), (3, "^")):
        pts = [(int(d[f"s{s0}_D0"]),) + fourth_order(d, s0) for L, d in sorted(data.items())
               if f"s{s0}_T" in d and (s0 >= 3 or (lab == "chaotic" and L in ALL))]
        if not pts: continue
        D, V, X = map(np.array, zip(*pts))
        a.loglog(D, V, mk + "-", color=col, mfc=col, label=f"{lab}, $s_0={s0}$, $V$")
        a.loglog(D, X, mk + "--", color=col, mfc="w", label=f"{lab}, $s_0={s0}$, $X$")
        rows[lab].append({"s0": s0, "D0": D.tolist(), "V": V.tolist(), "X": X.tolist()})
x = np.array([150, 1.2e4]); a.loglog(x, 2.2 / x, "k:", lw=0.8, label=r"$\propto D_{s_0}^{-1}$")
a.set_xlabel(r"number of multiplets $D_{s_0}$"); a.set_ylabel(r"$V$, $X$ (units of $1/16$)")
a.legend(ncol=2, loc="lower left", columnspacing=0.8, handlelength=2.2); a.set_ylim(6e-5, 0.06)
a.text(0.03, 0.93, "(a)", transform=a.transAxes, fontweight="bold")
NUM["fig1a"] = rows
b = ax[1]; rows = []
for lab, data, col, ss in (("chaotic", {**BIG, **ALL}, C[0], (1, 2, 3, 4)), ("integrable", CTRL, C[1], (3, 4))):
    for s0, mk in zip(ss, "os^v"):
        pts = [(int(d[f"s{s0}_D0"]), dev(d, L, s0)) for L, d in sorted(data.items()) if f"s{s0}_T" in d and (s0 >= 3 or L in ALL)]
        D, y = map(np.array, zip(*pts))
        b.loglog(D, y, mk + "-", color=col, mfc=col if lab == "chaotic" else "w", label=f"{lab}, $s_0={s0}$")
        rows.append({"model": lab, "s0": s0, "D0": D.tolist(), "dev": y.tolist()})
b.set_xlabel(r"number of multiplets $D_{s_0}$"); b.set_ylabel("max |ED $-$ group theory| (units of $1/16$)")
b.legend(loc="lower left"); b.text(0.90, 0.93, "(b)", transform=b.transAxes, fontweight="bold")
NUM["fig1b"] = rows
fig.tight_layout(pad=0.3, w_pad=1.2); fig.savefig("figures/fig1.pdf"); plt.close(fig)

# ---------------- Fig. 2: K4(t=0) of the four strings versus L ----------------
fig, a = plt.subplots(figsize=(3.4, 2.6))
Ls = np.unique(np.round(np.logspace(1, 3.3, 60)).astype(int)); Ls = Ls[Ls % 2 == 0]
free = {"zzzz": -1, "xzxz": -1, "xxzz": 0, "xzzx": 0}
rows = {}
for name, col in zip(NAMES, C):
    y = [(lambda v: (v[0] - v[1] - v[2]) / N16)(theory(int(L), 3, name)) for L in Ls]
    a.semilogx(Ls, y, "-", color=col, label=LAB[name])
    ed = [(L, combine(d, 3, name, "K4")[0].real / N16) for L, d in sorted(BIG.items())]
    a.semilogx(*zip(*ed), "o", color=col, mfc="w", mew=0.9)
    a.axhline(free[name], color="0.6", lw=0.5, ls=":")
    rows[name] = {"ED": ed, "theory_L18": float((lambda v: (v[0] - v[1] - v[2]) / N16)(theory(18, 3, name)))}
ins = a.inset_axes([0.47, 0.30, 0.50, 0.36])
for name, col in zip(("xxzz", "xzzx"), C[2:4]):
    ins.semilogx(Ls, [(lambda v: (v[0] - v[1] - v[2]) / N16)(theory(int(L), 3, name)) for L in Ls], "-", color=col)
    ins.semilogx(*zip(*[(L, combine(d, 3, name, "K4")[0].real / N16) for L, d in sorted(BIG.items())]), "o", color=col, mfc="w", mew=0.9)
ins.axhline(0, color="0.6", lw=0.5, ls=":"); ins.set_ylim(-0.085, 0.01); ins.tick_params(labelsize=6)
a.set_xlabel(r"system size $L$"); a.set_ylabel(r"$K_4(t=0)$ (units of $1/16$)"); a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, columnspacing=1.2)
NUM["fig2"] = rows
fig.tight_layout(pad=0.3); fig.savefig("figures/fig2.pdf"); plt.close(fig)

# ---------------- Fig. 3: spin dependence at t>0 and the rotor term ----------------
def per_s0(d, L, prime):
    ss = sorted(int(k[1:-3]) for k in d.files if k.endswith("_K4"))
    return {s0: (strip(d, s0, L) if prime else d[f"s{s0}_K4"].sum(0)) for s0 in ss}, {s0: int(d[f"s{s0}_D0"]) for s0 in ss}

def sector_sum(K, D):
    w = np.array([D[s] for s in sorted(D)], float)
    return sum(x * K[s] for x, s in zip(w, sorted(D))) / w.sum()

def spread(d, L, cut=0.98, prime=False):
    K, D = per_s0(d, L, prime); ss = sorted(D); w = []; left = cut * DIM[L]
    for s in ss:
        x = min(D[s], max(left, 0)); w.append(x); left -= x
    assert left <= 1e-6, (L, cut, left)   # the computed sectors must hold the fraction `cut` of the sector
    w = np.array(w); Sm = sum(x * K[s] for x, s in zip(w, ss)) / w.sum()
    return np.sqrt(sum(x * np.abs(K[s] - Sm) ** 2 for x, s in zip(w, ss)) / w.sum()) / abs(sector_sum(K, D)[0])

fig, ax = plt.subplots(1, 3, figsize=(6.8, 2.3))
a = ax[0]; d = FINE[16]; t = d["times"]; K, D = per_s0(d, 16, False); Kp, _ = per_s0(d, 16, True); n0 = abs(sector_sum(K, D)[0])
for s0, col in zip((1, 3, 4), C):
    a.plot(t, K[s0].imag / n0, "-", color=col, label=f"$s_0={s0}$")
    a.plot(t, Kp[s0].imag / n0, "--", color=col)
a.plot([], [], "k-", label=r"$H$"); a.plot([], [], "k--", label=r"$H-\kappa\mathbf{S}^2$")
a.axhline(0, color="0.6", lw=0.5); a.set_xlim(0, 4); a.set_xlabel(r"$t$"); a.set_ylabel(r"Im $K_4^{(s_0)}(t)$ / $|K_4(0)|$")
a.legend(loc="lower right", ncol=1); a.text(0.03, 0.92, "(a)", transform=a.transAxes, fontweight="bold")
NUM["fig3a"] = {f"s{s0}": {"t": t[[2, 4, 6]].tolist(), "H": (K[s0].imag / n0)[[2, 4, 6]].tolist(), "Hp": (Kp[s0].imag / n0)[[2, 4, 6]].tolist()} for s0 in (1, 3, 4)}
b = ax[1]
for L, col in zip((12, 14, 16), C):
    dd = FINE[L]; b.plot(dd["times"], dd["s2_K4"].sum(0).real / float(dd["s2_g2"]) ** 2, "-", color=col, label=f"$L={L}$")
dd = BIG[18]; b.plot(dd["times"], dd["s2_K4"].sum(0).real / float(dd["s2_g2"]) ** 2, "o", color=C[3], mfc="w", label="$L=18$")
b.axhline(0, color="0.6", lw=0.5); b.set_xlim(0, 6); b.set_xlabel(r"$t$"); b.set_ylabel(r"Re $K_4^{(s_0=2)}(t)$ / $k_2(0)^2$")
b.legend(loc="lower right"); b.text(0.03, 0.92, "(b)", transform=b.transAxes, fontweight="bold")
c = ax[2]; Lv = sorted(BIG); sp = {L: spread(BIG[L], L) for L in Lv}; rows = {}
for tt, col, mk in zip((0.5, 1.0, 1.5, 2.0), C, "os^v"):
    y = [sp[L][int(np.argmin(abs(BIG[L]["times"] - tt)))] for L in Lv]
    al = -np.polyfit(np.log(Lv), np.log(y), 1)[0]
    c.loglog(Lv, y, mk + "-", color=col, label=rf"$t={tt:g}$, $L^{{-{al:.2f}}}$"); rows[str(tt)] = {"L": Lv, "spread": y, "alpha": float(al)}
c.set_xticks(Lv); c.set_xticklabels([str(L) for L in Lv]); c.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
c.set_yticks([0.02, 0.05, 0.1]); c.set_yticklabels(["0.02", "0.05", "0.1"]); c.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
c.set_xlabel(r"system size $L$"); c.set_ylabel(r"spread over $s_0$"); c.legend(loc="lower left")
c.text(0.88, 0.92, "(c)", transform=c.transAxes, fontweight="bold")
NUM["fig3c"] = rows
NUM["fig3c_cut"] = {"coverage": {str(L): float(sum(per_s0(BIG[L], L, False)[1].values()) / DIM[L]) for L in Lv},
                    "alpha": {str(c_): [float(-np.polyfit(np.log(Lv), np.log([float(spread(BIG[L], L, cut=c_)[int(np.argmin(abs(BIG[L]["times"] - tt)))]) for L in Lv]), 1)[0]) for tt in (0.5, 1.0, 1.5, 2.0)] for c_ in (0.95, 0.96, 0.97, 0.98, 0.9848)}}
NUM["fig3c_rotor_removed"] = {str(tt): [float(spread(BIG[L], L, prime=True)[int(np.argmin(abs(BIG[L]["times"] - tt)))]) for L in Lv] for tt in (0.5, 1.0, 1.5, 2.0)}  # same spread for H - kappa S^2
fig.tight_layout(pad=0.3, w_pad=1.0); fig.savefig("figures/fig3.pdf"); plt.close(fig)

# ---------------- Fig. 4: crossing-channel product part ----------------
fig, a = plt.subplots(figsize=(3.4, 2.6)); rows = {}
for (ti, tt), col, mk in zip(((0, 0.0), (1, 0.5), (2, 1.0)), C, "os^"):
    for L, fill in ((16, True), (14, False)):
        d = ALL[L]; ss = [s0 for s0 in (1, 2, 3, 4, 5) if f"s{s0}_T" in d and int(d[f"s{s0}_D0"]) >= 250]
        x = np.array([s * (s + 1) for s in ss], float); y = np.array([split(d, s0, "xzxz")[0][ti].real / N16 * L * L for s0 in ss])
        a.plot(x, y, mk, color=col, mfc=col if fill else "w", label=rf"$t={tt:g}$, $L={L}$")
        if fill:
            bb, aa = np.polyfit(x, y, 1); xs = np.linspace(0, 32, 5); a.plot(xs, aa + bb * xs, "-", color=col, lw=0.7)
            rows[str(tt)] = {"s0": ss, "PL2": y.tolist(), "a_over_L": float(aa / L), "b": float(bb)}
xs = np.arange(1, 6); a.plot(xs * (xs + 1), [sum(theory(16, int(s), "xzxz")[1:]) / N16 * 256 for s in xs], "k+", ms=6, mew=0.9, label="group theory, $t=0$, $L=16$")
a.axhline(0, color="0.6", lw=0.5); a.set_xlabel(r"$s_0(s_0+1)$"); a.set_ylabel(r"$P_{xzxz}(t)\,L^2$ (units of $1/16$)")
a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0); NUM["fig4"] = rows
fig.tight_layout(pad=0.3); fig.savefig("figures/fig4.pdf"); plt.close(fig)

# ---------------- Fig. 5: second model (cross-linked two-leg ladder) ----------------
LAD = ld("k4all_L*_xladder.npz")
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5)); rows = []
a = ax[0]
for s0, mk, col in zip((1, 2, 3), "os^", C):
    pts = [(int(d[f"s{s0}_D0"]),) + fourth_order(d, s0) for L, d in sorted(LAD.items())]
    D, V, X = map(np.array, zip(*pts))
    a.loglog(D, V, mk + "-", color=col, mfc=col, label=f"$s_0={s0}$, $V$"); a.loglog(D, X, mk + "--", color=col, mfc="w", label=f"$s_0={s0}$, $X$")
    rows.append({"s0": s0, "D0": D.tolist(), "V": V.tolist(), "X": X.tolist()})
x = np.array([150, 4e3]); a.loglog(x, 2.2 / x, "k:", lw=0.8, label=r"$\propto D_{s_0}^{-1}$")
a.set_xlabel(r"number of multiplets $D_{s_0}$"); a.set_ylabel(r"$V$, $X$ (units of $1/16$)"); a.legend(ncol=2, loc="lower left", columnspacing=0.8)
a.text(0.92, 0.92, "(a)", transform=a.transAxes, fontweight="bold")
b = ax[1]; Lf = np.arange(11, 19.01, 0.5); rows_b = {}
for name, col in zip(NAMES, C):
    Lt = np.arange(12, 19, 2)
    b.plot(Lt, [(lambda v: (v[0] - v[1] - v[2]) / N16)(theory(int(L), 3, name)) for L in Lt], "-", color=col, lw=0.8, label=LAB[name])
    ch = [(L, combine(d, 3, name, "K4")[0].real / N16) for L, d in sorted(BIG.items())]
    la = [(L, combine(d, 3, name, "K4")[0].real / N16) for L, d in sorted(LAD.items())]
    b.plot(*zip(*ch), "o", color=col, mfc="w", mew=0.9); b.plot(*zip(*la), "x", color=col, mew=1.0, ms=4.5)
    rows_b[name] = {"ladder": la, "theory": [(int(L), float((lambda v: (v[0] - v[1] - v[2]) / N16)(theory(int(L), 3, name)))) for L in sorted(LAD)]}
b.plot([], [], "ko", mfc="w", label="chain"); b.plot([], [], "kx", label="ladder"); b.plot([], [], "k-", lw=0.8, label="group theory")
b.set_xticks([12, 14, 16, 18]); b.set_xlabel(r"system size $L$"); b.set_ylabel(r"$K_4(t=0)$ (units of $1/16$)")
b.legend(ncol=2, loc="center right", columnspacing=0.8); b.text(0.03, 0.05, "(b)", transform=b.transAxes, fontweight="bold")
fig.tight_layout(pad=0.3, w_pad=1.2); fig.savefig("figures/fig5.pdf"); plt.close(fig)
lad = {"fig5a": rows, "fig5b": rows_b, "gap": {}, "mu": {}, "dev": {}, "reg": {}, "imag_s1": {}}
JL = lambda L: 3.4 / (2 * (L - 1))
def kappa_lad(L):
    R = L // 2; return (R * 1.0 + (R - 1) * (0.8 + 1.2 + 0.5 + 0.3)) / (L * (L - 1))
for L, d in sorted(LAD.items()):
    lad["gap"][str(L)] = [float(d[f"s{s}_gap"]) for s in (1, 2, 3, 4)]
    mu = [float(x) for s in (1, 2, 3, 4) for x in d[f"s{s}_mu"] if np.isfinite(x)]
    lad["mu"][str(L)] = {"min": min(mu), "max": max(mu), "Jj_over_2Lm1": JL(L), "kappa": kappa_lad(L)}
    lad["dev"][str(L)] = {str(s): float(dev(d, L, s)) for s in (1, 2, 3, 4)}
    ss = [s for s in (1, 2, 3, 4, 5) if f"s{s}_T" in d and int(d[f"s{s}_D0"]) >= 250]
    if len(ss) >= 3:
        lad["reg"][str(L)] = {}
        for ti, tt in ((1, "0.5"), (2, "1.0")):
            xx = np.array([s * (s + 1) for s in ss], float); yy = np.array([split(d, s, "xzxz")[0][ti].real / N16 * L * L for s in ss])
            bb, aa = np.polyfit(xx, yy, 1); lad["reg"][str(L)][tt] = {"a_over_L": float(aa / L), "b": float(bb), "rms_over_range": float(np.sqrt(((aa + bb * xx - yy) ** 2).mean()) / (yy.max() - yy.min()))}
    Cs = lambda s: s * (s + 1.0); pp = d["s1_paths"]; dl = Cs(1) - Cs(pp[:, 0]) + Cs(pp[:, 1]) - Cs(pp[:, 2]); w1 = path_weights(1, pp, "zzzz")
    k = w1 @ d["s1_K4"]; kp = w1 @ (d["s1_K4"] * np.exp(-1j * kappa_lad(L) * dl[:, None] * d["times"][None, :])); n0 = abs(k[0])
    lad["imag_s1"][str(L)] = {"H": [float(k[i].imag / n0) for i in (1, 2, 3)], "Hp": [float(kp[i].imag / n0) for i in (1, 2, 3)]}
# chain in the same SU(2)-invariant ensemble, for the comparison of the rotor removal
dch = ALL[16]; pp = dch["s1_paths"]; Cs = lambda s: s * (s + 1.0); dl = Cs(1) - Cs(pp[:, 0]) + Cs(pp[:, 1]) - Cs(pp[:, 2]); w1 = path_weights(1, pp, "zzzz")
k = w1 @ dch["s1_K4"]; kp = w1 @ (dch["s1_K4"] * np.exp(-1j * kappa(16) * dl[:, None] * dch["times"][None, :])); n0 = abs(k[0])
lad["imag_s1_chain_L16"] = {"H": [float(k[i].imag / n0) for i in (1, 2, 3)], "Hp": [float(kp[i].imag / n0) for i in (1, 2, 3)]}
L1 = ld("k4all_L*_ladder.npz")  # single-diagonal ladder: the J1-J2 chain lattice with other couplings
lad["single_diagonal_L16_s3"] = dict(zip(("V", "X"), map(float, fourth_order(L1[16], 3)))); lad["single_diagonal_L16_s3"]["dev"] = float(dev(L1[16], 16, 3))
NUM["ladder"] = lad

# ---------------- Fig. 6: chain of spin-1 sites ----------------
import spin1  # noqa: E402
S1 = ld("k4all_L*_spin1.npz"); N1 = 4 / 9.0   # k2^2 with k2 = <(S^z)^2> = 2/3
th1 = lambda L, s0, n: theory(L, s0, n, 1)
k4th = lambda v: v[0] - v[1] - v[2]
fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.5)); rows = []
a = ax[0]
for s0, mk, col in zip((1, 2, 3), "os^", C):
    pts = [(int(d[f"s{s0}_D0"]),) + tuple(v * N16 / N1 for v in fourth_order(d, s0)) for L, d in sorted(S1.items())]
    D, V, X = map(np.array, zip(*pts))
    a.loglog(D, V, mk + "-", color=col, mfc=col, label=f"$s_0={s0}$, $V$"); a.loglog(D, X, mk + "--", color=col, mfc="w", label=f"$s_0={s0}$, $X$")
    rows.append({"s0": s0, "D0": D.tolist(), "V": V.tolist(), "X": X.tolist(),
                 "exp_V": float(-np.polyfit(np.log(D), np.log(V), 1)[0]), "exp_X": float(-np.polyfit(np.log(D), np.log(X), 1)[0])})
x = np.array([200, 8e3]); a.loglog(x, 3.0 / x, "k:", lw=0.8, label=r"$\propto D_{s_0}^{-1}$")
a.set_xlabel(r"number of multiplets $D_{s_0}$"); a.set_ylabel(r"$V$, $X$ (units of $k_2^2$)"); a.legend(ncol=2, loc="lower left", columnspacing=0.8)
a.text(0.92, 0.92, "(a)", transform=a.transAxes, fontweight="bold")
b = ax[1]; rows_b = {}; FREE1 = {"zzzz": -0.5, "xzxz": 0.0, "xxzz": -0.25, "xzzx": -0.25}
Lt = np.arange(min(S1), max(S1) + 1)
for name, col in zip(NAMES, C):
    tv = [k4th(th1(int(L), 2, name)) / N1 for L in Lt]
    b.plot(Lt, tv, "-", color=col, lw=0.8, label=LAB[name])
    ed = [(L, combine(d, 2, name, "K4")[0].real / N1) for L, d in sorted(S1.items())]
    b.plot(*zip(*ed), "o", color=col, mfc="w", mew=0.9); b.plot([Lt[-1] + 0.45], [FREE1[name]], "<", color=col, ms=4)
    rows_b[name] = {"ED": ed, "theory": [(int(L), float(v)) for L, v in zip(Lt, tv)]}
b.plot([], [], "ko", mfc="w", label="ED"); b.plot([], [], "k-", lw=0.8, label="group theory"); b.plot([], [], "k<", ms=4, label="free value")
b.set_xticks(Lt); b.set_xlim(Lt[0] - 0.3, Lt[-1] + 0.7); b.set_xlabel(r"system size $L$"); b.set_ylabel(r"$K_4(t=0)$ (units of $k_2^2$)")
b.legend(ncol=2, loc="center left", columnspacing=0.8); b.text(0.03, 0.05, "(b)", transform=b.transAxes, fontweight="bold")
fig.tight_layout(pad=0.3, w_pad=1.2); fig.savefig("figures/fig6.pdf"); plt.close(fig)
sp = {"fig6a": rows, "fig6b": rows_b, "gap": {}, "mu": {}, "dev": {}, "reg": {}, "imag": {}}
for L, d in sorted(S1.items()):
    sp["gap"][str(L)] = [float(d[f"s{s}_gap"]) for s in (1, 2, 3, 4)]
    mu = [float(x) for s in (1, 2, 3, 4) for x in d[f"s{s}_mu"] if np.isfinite(x)]
    sp["mu"][str(L)] = {"min": min(mu), "max": max(mu), "Jj_over_2Lm1": spin1.Jsite(L) / (2 * (L - 1)), "kappa": spin1.kappa(L), "Jj": spin1.Jsite(L)}
    sp["dev"][str(L)] = {}
    for s0 in (1, 2, 3, 4):
        o = 0
        for n in NAMES:
            M, C1, C2 = th1(L, s0, n); m, k, pp_ = combine(d, s0, n, "T")[0].real, combine(d, s0, n, "K4")[0].real, split(d, s0, n)[0][0].real
            o = max(o, abs(m - M), abs(pp_ - C1 - C2), abs(k - (M - C1 - C2)))
        sp["dev"][str(L)][str(s0)] = float(o / N1)
    ss = [s for s in (1, 2, 3, 4, 5) if f"s{s}_T" in d and int(d[f"s{s}_D0"]) >= 250]
    if len(ss) >= 3:
        xx = np.array([s * (s + 1) for s in ss], float); yy = np.array([split(d, s, "xzxz")[0][1].real / N1 * L * L for s in ss])
        bb, aa = np.polyfit(xx, yy, 1); sp["reg"][str(L)] = {"s0": ss, "a_over_L": float(aa / L), "b": float(bb), "rms_over_range": float(np.sqrt(((aa + bb * xx - yy) ** 2).mean()) / (yy.max() - yy.min()))}
        y0 = np.array([split(d, s, "xzxz")[0][0].real / N1 * L * L for s in ss]); b0, a0 = np.polyfit(xx, y0, 1)
        sp["reg"][str(L)]["rms_over_range_t0"] = float(np.sqrt(((a0 + b0 * xx - y0) ** 2).mean()) / (y0.max() - y0.min()))
    sp["imag"][str(L)] = {}
    for s0 in (1, 3):
        Cs = lambda s: s * (s + 1.0); pp = d[f"s{s0}_paths"]; dl = Cs(s0) - Cs(pp[:, 0]) + Cs(pp[:, 1]) - Cs(pp[:, 2]); w1 = path_weights(s0, pp, "zzzz")
        k = w1 @ d[f"s{s0}_K4"]; kp = w1 @ (d[f"s{s0}_K4"] * np.exp(-1j * spin1.kappa(L) * dl[:, None] * d["times"][None, :])); n0 = abs(k[0])
        sp["imag"][str(L)][str(s0)] = {"H": [float(k[i].imag / n0) for i in (1, 2, 3)], "Hp": [float(kp[i].imag / n0) for i in (1, 2, 3)]}
# group theory at large L for on-site spins 1/2 to 2: coefficient of 1/L in K4(0) divided by sigma(sigma+1)
sp["coeff_1overL_over_sigma_sigma1"] = {}
for sig in (0.5, 1, 1.5, 2):
    sp["coeff_1overL_over_sigma_sigma1"][str(sig)] = {}
    for n in ("xzxz", "xxzz", "xzzx"):
        ka, kb, kc = (k4th(theory(L, 2, n, sig)) for L in (100, 200, 400))
        sp["coeff_1overL_over_sigma_sigma1"][str(sig)][n] = float((2 * (kb - kc) / (1 / 200 - 1 / 400) - (ka - kb) / (1 / 100 - 1 / 200)) / (sig * (sig + 1)))   # 1/L^2 term removed
sp["zzzz_L2_L400"] = {str(s0): float(400 ** 2 * (k4th(th1(400, s0, "zzzz")) / N1 + 0.5)) for s0 in (1, 2, 3, 4)}
sp["Pxzxz_times_L_L400"] = {str(s0): float(400 * sum(th1(400, s0, "xzxz")[1:]) / N1) for s0 in (1, 2, 3, 4)}
sp["reg_theory_t0"] = {}
for L in (11, 40, 400):
    xx = np.array([s * (s + 1) for s in (1, 2, 3, 4, 5)], float); yy = np.array([sum(th1(L, s, "xzxz")[1:]) / N1 * L * L for s in (1, 2, 3, 4, 5)]); bb, aa = np.polyfit(xx, yy, 1)
    sp["reg_theory_t0"][str(L)] = {"b": float(bb), "rms_over_range": float(np.sqrt(((aa + bb * xx - yy) ** 2).mean()) / (yy.max() - yy.min()))}
sp["free_check_L400_s2"] = {n: float(k4th(th1(400, 2, n)) / N1) for n in NAMES}
NUM["spin1"] = sp

# ---------------- numbers quoted in the text and tables ----------------
import mixed
TX = {}
TX["table_rotor"] = {}
for L in (10, 12, 14):
    Mo = json.load(open(os.path.join(DATA, f"moments_L{L}_m1.json")))
    v = [rec[nu]["mu_H"] / ((int(s0) + int(nu)) * (int(s0) + int(nu) + 1) - int(s0) * (int(s0) + 1)) for s0, rec in Mo.items() for nu in ("-1", "1") if nu in rec]
    TX["table_rotor"][str(L)] = {"min": min(v), "max": max(v), "Jj_over_2Lm1": 3.2 / (2 * (L - 1)), "kappa": kappa(L)}
TX["kappa_ratio_L1000"] = (3.2 / (2 * 999)) / kappa(1000)
Lv = sorted(BIG); D2 = [int(BIG[L]["s2_D0"]) for L in Lv]
cz = [np.abs((BIG[L]["s2_cov1r"] + BIG[L]["s2_cov2r"]).sum(0)).max() / float(BIG[L]["s2_g2"]) ** 2 for L in Lv]
xz = [np.abs(BIG[L]["s2_X12"].sum(0)).max() / float(BIG[L]["s2_g2"]) ** 2 for L in Lv]
TX["zzzz_s2"] = {"D0": D2, "cov": cz, "cross": xz, "exp_cov": float(-np.polyfit(np.log(D2), np.log(cz), 1)[0]), "exp_cross": float(-np.polyfit(np.log(D2), np.log(xz), 1)[0])}
TX["zzzz_s2_covraw"] = {str(L): float(np.abs((FINE[L]["s2_cov1"] + FINE[L]["s2_cov2"]).sum(0))[FINE[L]["times"] <= 3].max() / float(FINE[L]["s2_g2"]) ** 2) for L in (12, 14, 16)}
un = {}
for L in (10, 12, 14, 16):
    Rj = json.load(open(os.path.join(DATA, f"pilot_L{L}_J2_0.6_0.9.json")))
    cells = [(1 if m == "0" else 2, rec) for m, sec in Rj["sectors"].items() for rec in sec["sz"].values()]
    Dt = sum(w * c["D"] for w, c in cells); p = np.array([w * c["D"] / Dt for w, c in cells])
    k2 = np.array([c["raw"][0] / c["D"] for w, c in cells]); cac = np.array([c["raw"][1] / c["D"] for w, c in cells]); x = np.array([c["raw"][2] / c["D"] for w, c in cells])
    K = (p * k2).sum(); between = (p * (k2 - K) ** 2).sum() / K ** 2
    un[str(L)] = {"r_minus_1": float(between + (p * (cac - k2 ** 2)).sum() / K ** 2), "between": float(between), "cross": float((p * x).sum() / K ** 2)}
    if L >= 12:
        gr = [rec["gap_ratio"] for rec in Rj["sectors"]["0"]["sz"].values() if rec["D"] >= 130]
        un[str(L)]["gap_ratio_min"], un[str(L)]["gap_ratio_max"] = min(gr), max(gr)
        Rc = json.load(open(os.path.join(DATA, f"pilot_L{L}_J2_0.0_0.0.json")))
        gc = [rec["gap_ratio"] for rec in Rc["sectors"]["0"]["sz"].values() if rec["D"] >= 130]
        un[str(L)]["gap_ratio_control_min"], un[str(L)]["gap_ratio_control_max"] = min(gc), max(gc)
TX["unresolved_sz"] = un
d = BIG[18]; s0 = 3; paths = [tuple(int(v) for v in pp) for pp in d["s3_paths"]]; cc = (d["s3_T"] - d["s3_K4"])[:, 0]
def weight_m(s0, pth, q, m0):
    if sum(q) != 0: return 0.0
    cyc = (s0,) + pth + (s0,); Cp = np.prod([mixed.cg(b, 1, 0, a, 1) for a, b in zip(cyc, cyc[1:])]); m, term = m0, 1.0
    for (a, b), qq in zip(zip(cyc, cyc[1:]), q):
        mb = m - qq
        if abs(mb) > b: return 0.0
        term *= mixed.cg(b, mb, qq, a, m); m = mb
    return term / Cp
TX["xzxz_fixed_m_L18_s3"] = [float((np.array([sum(c * weight_m(3, pp, q, m0) for c, q in mixed.STRINGS["xzxz"]) for pp in paths]) @ cc).real / N16) for m0 in range(0, 4)]
canc = {}
for L in Lv:
    dd = BIG[L]; w = path_weights(3, dd["s3_paths"], "xzxz"); c1 = (dd["s3_T"] - dd["s3_K4"])[:, 1]
    canc[str(L)] = float(abs(w @ c1) / np.abs(w * c1).sum())
TX["xzxz_cancellation_t0.5_s3"] = canc
reg = {}
for ti, tt in ((1, "0.5"), (2, "1.0")):
    reg[tt] = {}
    for L, dd in sorted({**BIG, **ALL}.items()):
        ss = [s for s in (1, 2, 3, 4, 5) if f"s{s}_T" in dd and int(dd[f"s{s}_D0"]) >= 250 and (s >= 3 or L in ALL)]
        if len(ss) < 3: continue
        xx = np.array([s * (s + 1) for s in ss], float); yy = np.array([split(dd, s, "xzxz")[0][ti].real / N16 * L * L for s in ss])
        bb, aa = np.polyfit(xx, yy, 1)
        reg[tt][str(L)] = {"s0": ss, "a_over_L": float(aa / L), "b": float(bb), "rms_over_range": float(np.sqrt(((aa + bb * xx - yy) ** 2).mean()) / (yy.max() - yy.min()))}
TX["xzxz_regression"] = reg
K18, D18 = per_s0(BIG[18], 18, False); S18 = sector_sum(K18, D18)
TX["sector_sum_imag_L18"] = float(np.abs(S18.imag).max() / abs(S18[0]))
K16, D16 = per_s0(FINE[16], 16, False); Kp16, _ = per_s0(FINE[16], 16, True); n16 = abs(sector_sum(K16, D16)[0]); t16 = FINE[16]["times"]
TX["imag_s1_L16"] = {f"{tt:g}": {"H": float(K16[1].imag[int(np.argmin(abs(t16 - tt)))] / n16), "Hp": float(Kp16[1].imag[int(np.argmin(abs(t16 - tt)))] / n16)} for tt in (0.5, 1.0, 1.5, 2.0)}
TX["Pxzxz_s1_theory"] = {str(L): float(sum(theory(L, 1, "xzxz")[1:]) / N16 + 2 * (L - 2) / L ** 2) for L in (12, 100, 1000)}
th = {n: theory(10 ** 5, 3, n) for n in NAMES}
TX["coeff_L1e5_s3"] = {n: float(((v[0] - v[1] - v[2]) / N16 - {"zzzz": -1, "xzxz": -1, "xxzz": 0, "xzzx": 0}[n]) * 10 ** 5) for n, v in th.items()}
TX["xzxz_C1_C2_times_L_L1e5_s3"] = [float(th["xzxz"][1] / N16 * 10 ** 5), float(th["xzxz"][2] / N16 * 10 ** 5)]
TX["extremum_L"] = {n: int(min(range(10, 120, 2), key=lambda L: (lambda v: v[0] - v[1] - v[2])(theory(L, 3, n)))) for n in ("xxzz", "xzzx")}
# ---------------- ladder: tests beyond Fig. 5 (unresolved ensembles, spread over sectors, fixed m, L = 18) ----------------
LB = ld("k4big_L*_m1_xladder.npz"); lx = {"unresolved_sz": {}, "spread": {}}
for L in (10, 12, 14, 16):
    Rj = json.load(open(os.path.join(DATA, f"pilot_L{L}_xladder.json")))
    cells = [(1 if m == "0" else 2, rec) for m, sec in Rj["sectors"].items() for rec in sec["sz"].values()]
    Dt = sum(w * c["D"] for w, c in cells); p = np.array([w * c["D"] / Dt for w, c in cells])
    k2 = np.array([c["raw"][0] / c["D"] for w, c in cells]); cac = np.array([c["raw"][1] / c["D"] for w, c in cells]); x = np.array([c["raw"][2] / c["D"] for w, c in cells])
    K = (p * k2).sum(); between = (p * (k2 - K) ** 2).sum() / K ** 2
    lx["unresolved_sz"][str(L)] = {"r_minus_1": float(between + (p * (cac - k2 ** 2)).sum() / K ** 2), "between": float(between), "cross": float((p * x).sum() / K ** 2)}
Lb = sorted(LB); spl = {L: spread(LB[L], L) for L in Lb}
for tt in (0.5, 1.0, 1.5, 2.0):
    i = int(np.argmin(abs(LB[Lb[0]]["times"] - tt))); y = [float(spl[L][i]) for L in Lb]
    lx["spread"][str(tt)] = {"L": Lb, "spread": y, "alpha": float(-np.polyfit(np.log(Lb), np.log(y), 1)[0])}
Kl, Dl = per_s0(LB[18], 18, False); Sl = sector_sum(Kl, Dl); lx["sector_sum_imag_L18"] = float(np.abs(Sl.imag).max() / abs(Sl[0]))
d = LB[18]; paths = [tuple(int(v) for v in pp) for pp in d["s3_paths"]]; cc = (d["s3_T"] - d["s3_K4"])[:, 0]
lx["xzxz_fixed_m_L18_s3"] = [float((np.array([sum(c * weight_m(3, pp, q, m0) for c, q in mixed.STRINGS["xzxz"]) for pp in paths]) @ cc).real / N16) for m0 in range(0, 4)]
lx["L18_s3"] = dict(zip(("V", "X"), map(float, fourth_order(LB[18], 3)))); lx["L18_s3"]["dev"] = float(dev(LB[18], 18, 3)); lx["L18_s3"]["D0"] = int(LB[18]["s3_D0"])
D2 = [int(LB[L]["s2_D0"]) for L in Lb]
cz = [np.abs((LB[L]["s2_cov1r"] + LB[L]["s2_cov2r"]).sum(0)).max() / float(LB[L]["s2_g2"]) ** 2 for L in Lb]
xz = [np.abs(LB[L]["s2_X12"].sum(0)).max() / float(LB[L]["s2_g2"]) ** 2 for L in Lb]
lx["zzzz_s2"] = {"D0": D2, "exp_cov": float(-np.polyfit(np.log(D2), np.log(cz), 1)[0]), "exp_cross": float(-np.polyfit(np.log(D2), np.log(xz), 1)[0])}
NUM["ladder_extra"] = lx
# ---------------- spin-1 chain: tests beyond Fig. 6 (integrable control, spread over sectors, unresolved ensembles, fixed m) ----------------
from kin import multiplets  # noqa: E402
SB, ST = ld("k4big_L*_m1_spin1.npz"), ld("k4big_L*_m1_spin1tb.npz"); sx = {"control": {}, "chaotic_m1": {}, "unresolved_sz": {}, "spread": {}, "gap": {}}
def dev1(d, L, s0):
    o = 0
    for n in NAMES:
        M, C1, C2 = th1(L, s0, n); m, k, pp_ = combine(d, s0, n, "T")[0].real, combine(d, s0, n, "K4")[0].real, split(d, s0, n)[0][0].real
        o = max(o, abs(m - M), abs(pp_ - C1 - C2), abs(k - (M - C1 - C2)))
    return float(o / N1)
for key, data in (("chaotic_m1", SB), ("control", ST)):
    for s0 in (3, 4):
        Ls = sorted(data)
        sx[key][str(s0)] = {"L": Ls, "D0": [int(data[L][f"s{s0}_D0"]) for L in Ls], "V": [float(fourth_order(data[L], s0)[0] * N16 / N1) for L in Ls],
                            "X": [float(fourth_order(data[L], s0)[1] * N16 / N1) for L in Ls], "dev": [dev1(data[L], L, s0) for L in Ls]}
    sx["gap"][key] = {str(L): [float(data[L][f"s{s}_gap"]) for s in (1, 2, 3, 4, 5)] for L in sorted(data)}
dim1 = lambda L: sum(v for k, v in multiplets(L, 2).items() if k >= 2)   # dimension of the S^z=1 sector = number of multiplets with s >= 1
Ls = sorted(SB); spv = {}
for L in Ls:
    d = SB[L]; ss = sorted(int(k[1:-3]) for k in d.files if k.endswith("_K4")); K = {s: d[f"s{s}_K4"].sum(0) for s in ss}; D = {s: int(d[f"s{s}_D0"]) for s in ss}
    w = []; left = 0.98 * dim1(L)
    for s in ss:
        x = min(D[s], max(left, 0)); w.append(x); left -= x
    assert left <= 1e-6, (L, left)
    w = np.array(w); Sm = sum(x * K[s] for x, s in zip(w, ss)) / w.sum(); Sall = sector_sum(K, D)
    spv[L] = np.sqrt(sum(x * np.abs(K[s] - Sm) ** 2 for x, s in zip(w, ss)) / w.sum()) / abs(Sall[0])
    sx.setdefault("sector_sum_imag", {})[str(L)] = float(np.abs(Sall.imag).max() / abs(Sall[0])); sx.setdefault("coverage", {})[str(L)] = float(sum(D.values()) / dim1(L))
for tt in (0.5, 1.0, 1.5, 2.0):
    i = int(np.argmin(abs(SB[Ls[0]]["times"] - tt))); y = [float(spv[L][i]) for L in Ls]
    sx["spread"][str(tt)] = {"L": Ls, "spread": y, "alpha": float(-np.polyfit(np.log(Ls), np.log(y), 1)[0])}
D2 = [int(SB[L]["s2_D0"]) for L in Ls]
cz = [np.abs((SB[L]["s2_cov1r"] + SB[L]["s2_cov2r"]).sum(0)).max() / float(SB[L]["s2_g2"]) ** 2 for L in Ls]
xz = [np.abs(SB[L]["s2_X12"].sum(0)).max() / float(SB[L]["s2_g2"]) ** 2 for L in Ls]
sx["zzzz_s2"] = {"D0": D2, "cov": [float(v) for v in cz], "cross": [float(v) for v in xz], "exp_cov": float(-np.polyfit(np.log(D2), np.log(cz), 1)[0]), "exp_cross": float(-np.polyfit(np.log(D2), np.log(xz), 1)[0])}
for f in sorted(glob.glob(os.path.join(DATA, "pilot_L*_spin1.json"))):
    Rj = json.load(open(f)); L = Rj["L"]
    cells = [(1 if m == "0" else 2, int(m), rec) for m, sec in Rj["sectors"].items() for rec in sec["sz"].values()]
    Dt = sum(w * c["D"] for w, m, c in cells); p = np.array([w * c["D"] / Dt for w, m, c in cells]); ms = np.array([m for w, m, c in cells])
    k2 = np.array([c["raw"][0] / c["D"] for w, m, c in cells]); cac = np.array([c["raw"][1] / c["D"] for w, m, c in cells]); x = np.array([c["raw"][2] / c["D"] for w, m, c in cells])
    K = (p * k2).sum(); between = (p * (k2 - K) ** 2).sum() / K ** 2
    bm = sum(p[ms == m].sum() * ((p[ms == m] * k2[ms == m]).sum() / p[ms == m].sum() - K) ** 2 for m in set(ms)) / K ** 2
    assert Dt == 3 ** L
    sx["unresolved_sz"][str(L)] = {"r_minus_1": float(between + (p * (cac - k2 ** 2)).sum() / K ** 2), "between": float(between), "between_m": float(bm), "between_s_given_m": float(between - bm), "cross": float((p * x).sum() / K ** 2)}
def between_theory(L):
    """between-sector variance of the second cumulant of S^z_j for spin-1 sites from exact sector traces of (S^z_j)^2, with <S^z_j> = m/L"""
    st = np.arange(3 ** L); dg = (st[:, None] // 3 ** np.arange(L)[None, :]) % 3 - 1; mt = dg.sum(1); q = (dg ** 2).sum(1) / L
    T = {m: q[mt == m].sum() for m in range(L + 1)}; Ds = {k // 2: v for k, v in multiplets(L, 2).items()}; b = {}
    for m in range(L, -1, -1):   # <(S^z_j)^2>_{s,m} = 2/3 + b_s [3m^2 - s(s+1)]  (rank 0 + rank 2)
        f = 3 * m * m - m * (m + 1)
        b[m] = (T[m] - sum(Ds[s] * (2 / 3 + b[s] * (3 * m * m - s * (s + 1))) for s in range(m + 1, L + 1)) - Ds[m] * 2 / 3) / (Ds[m] * f) if f else 0.0
    assert abs(sum(Ds[s] * (2 / 3 - b[s] * s * (s + 1)) for s in range(L + 1)) - T[0]) < 1e-9 * T[0]
    cells = [(1 if m == 0 else 2, m, s) for m in range(L + 1) for s in range(m, L + 1) if Ds[s]]
    p = np.array([w * Ds[s] for w, m, s in cells], float); p /= p.sum(); ms = np.array([m for w, m, s in cells])
    k2 = np.array([2 / 3 + b[s] * (3 * m * m - s * (s + 1)) - m * m / L ** 2 for w, m, s in cells]); K = (p * k2).sum(); bet = (p * (k2 - K) ** 2).sum() / K ** 2
    bm = sum(p[ms == m].sum() * ((p[ms == m] * k2[ms == m]).sum() / p[ms == m].sum() - K) ** 2 for m in set(ms)) / K ** 2
    return {"between": float(bet), "between_s_given_m": float(bet - bm)}
sx["between_theory"] = {L: between_theory(int(L)) for L in sx["unresolved_sz"]}
Lm = max(S1); d = S1[Lm]; paths = [tuple(int(v) for v in pp) for pp in d["s3_paths"]]; cc = (d["s3_T"] - d["s3_K4"])[:, 0]
sx["xzxz_fixed_m_s3"] = {"L": Lm, "values": [float((np.array([sum(c * weight_m(3, pp, q, m0) for c, q in mixed.STRINGS["xzxz"]) for pp in paths]) @ cc).real / N1) for m0 in range(0, 4)]}
NUM["spin1_extra"] = sx
# ---------------- checks behind statements of the framework ----------------
ck = {}
# covariance at t=0 with and without removal of the smooth energy dependence (s0 = 3, maximum over the four strings)
ck["V_t0_s3"] = {str(L): {k: float(max(abs((path_weights(3, d["s3_paths"], n) @ (d[f"s3_{a}1{r}"] + d[f"s3_{a}2{r}"]))[0]) for n in NAMES) / N16)
                          for k, a, r in (("raw", "cov", ""), ("detrended", "cov", "r"))} for L, d in sorted(BIG.items())}
# mean energy change per unit of the Casimir difference against J_j / [2 (L - 1)]: an identity for bilinear Hamiltonians
os.environ["MODEL"] = "xladder"; import importlib; importlib.reload(models_mod := __import__("models"))
mud = lambda data, Jsite: float(max(np.abs(v[np.isfinite(v)] - Jsite(L) / (2 * (L - 1))).max() for L, d in data.items() for k in d.files if k.endswith("_mu") for v in [d[k]]))
ck["mu_identity_dev"] = {"xladder": mud(LB, models_mod.Jsite), "spin1": mud(SB, spin1.Jsite), "chain": mud({12: BIG[12]}, lambda L: 3.2)}
tb = ST[max(ST)]; v = np.concatenate([tb[k][np.isfinite(tb[k])] for k in tb.files if k.endswith("_mu")])
ck["mu_control_spin1"] = {"L": max(ST), "min": float(v.min()), "max": float(v.max())}
# the two pairings of P_xzxz at large L (Appendix B): -4/3 s0(s0+1)/L^2 and -2/L in units of 1/16
with np.errstate(all="ignore"):
    ck["pairings_L2000"] = {str(s0): (lambda t: {"first_times_L2_over_C": float(t[1] / N16 * 2000 ** 2 / (s0 * (s0 + 1))), "nested_times_L": float(t[2] / N16 * 2000)})(theory(2000, s0, "xzxz")) for s0 in (1, 3)}
f = os.path.join(DATA, "detrend_order.json")
if os.path.exists(f):
    ck["detrend_order"] = json.load(open(f))
NUM["checks"] = ck
NUM["text"] = TX
json.dump(NUM, open("figures/numbers.json", "w"), indent=1)
print("figures written:", sorted(os.listdir("figures")))
