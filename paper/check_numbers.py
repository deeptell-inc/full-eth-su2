"""Compare the numbers printed in main.tex with figures/numbers.json (run after make_figures.py).

Each entry: (where it is quoted, value as printed, value recomputed from the result files, relative tolerance).
"""
import json

N = json.load(open("figures/numbers.json")); T = N["text"]
f1a = {(lab, r["s0"]): r for lab, rows in N["fig1a"].items() for r in rows}
f1b = {(r["model"], r["s0"]): r for r in N["fig1b"]}
C = []
add = lambda where, printed, computed, tol=0.03: C.append((where, printed, computed, tol))
add("IV.A V s0=3 first", 1.5e-2, f1a["chaotic", 3]["V"][0]); add("IV.A V s0=3 last", 7.7e-4, f1a["chaotic", 3]["V"][-1])
add("IV.A X s0=3 first", 1.6e-2, f1a["chaotic", 3]["X"][0]); add("IV.A X s0=3 last", 5.2e-4, f1a["chaotic", 3]["X"][-1])
add("IV.A V s0=1 first", 1.1e-2, f1a["chaotic", 1]["V"][0]); add("IV.A X s0=1 first", 1.4e-2, f1a["chaotic", 1]["X"][0])
add("IV.A V s0=1 last", 2.4e-3, f1a["chaotic", 1]["V"][-1]); add("IV.A X s0=1 last", 1.7e-3, f1a["chaotic", 1]["X"][-1])
add("IV.A zzzz exponent cov", 0.76, T["zzzz_s2"]["exp_cov"], 0.01); add("IV.A zzzz exponent cross", 0.88, T["zzzz_s2"]["exp_cross"], 0.01)
add("IV.A control V first", 1.8e-2, f1a["integrable", 3]["V"][0]); add("IV.A control V last", 1.6e-2, f1a["integrable", 3]["V"][-1])
add("IV.A control X first", 2.7e-2, f1a["integrable", 3]["X"][0]); add("IV.A control X last", 8.8e-3, f1a["integrable", 3]["X"][-1])
add("IV.A raw cov L=12", 6.9e-2, T["zzzz_s2_covraw"]["12"]); add("IV.A raw cov L=16", 4.9e-2, T["zzzz_s2_covraw"]["16"])
for name, ed, th in (("zzzz", -0.7233, -0.7250), ("xzxz", -0.6073, -0.6097), ("xxzz", -0.0535, -0.0529), ("xzzx", -0.0625, -0.0625)):
    add(f"Table I ED {name}", ed, N["fig2"][name]["ED"][-1][1], 0.002); add(f"Table I theory {name}", th, N["fig2"][name]["theory_L18"], 0.002)
for name, c in (("xzxz", 6), ("xxzz", -2), ("xzzx", -4)):
    add(f"Table I coefficient {name}", c, T["coeff_L1e5_s3"][name], 0.002)
add("IV.B dev s0=3 L=12", 3.6e-2, f1b["chaotic", 3]["dev"][0]); add("IV.B dev s0=3 L=18", 2.6e-3, f1b["chaotic", 3]["dev"][-1])
for v, c in zip((3.7e-2, 3.3e-2, 3.0e-2), f1b["integrable", 3]["dev"]): add("IV.B control dev", v, c)
add("IV.B extremum xzzx", 26, T["extremum_L"]["xzzx"], 1e-9); add("IV.B extremum xxzz", 20, T["extremum_L"]["xxzz"], 1e-9)
for L, v in (("10", 0.177778), ("12", 0.145455), ("14", 0.123077)):
    add(f"Table II measured L={L} (min)", v, T["table_rotor"][L]["min"], 1e-5); add(f"Table II measured L={L} (max)", v, T["table_rotor"][L]["max"], 1e-5)
    add(f"Table II Jj L={L}", v, T["table_rotor"][L]["Jj_over_2Lm1"], 1e-5)
for L, v in (("10", 0.166667), ("12", 0.140152), ("14", 0.120879)): add(f"Table II kappa L={L}", v, T["table_rotor"][L]["kappa"], 1e-5)
add("IV.C kappa_j/kappa at L=1000", 0.92, T["kappa_ratio_L1000"], 0.01)
add("IV.C sector-sum imaginary part", 7e-4, T["sector_sum_imag_L18"], 0.08)
for tt, h, hp in (("0.5", 0.034, 0.001), ("1", 0.079, 0.019), ("1.5", 0.049, 0.042)):
    add(f"IV.C Im s0=1 H t={tt}", h, T["imag_s1_L16"][tt]["H"]); add(f"IV.C Im s0=1 H' t={tt}", hp, T["imag_s1_L16"][tt]["Hp"], 0.35 if hp < 0.005 else 0.03)
assert T["imag_s1_L16"]["2"]["Hp"] > T["imag_s1_L16"]["2"]["H"], "t=2: rotor-free value should be the larger one"
add("IV.C spread t=1 L=12", 0.100, N["fig3c"]["1.0"]["spread"][0]); add("IV.C spread t=1 L=18", 0.071, N["fig3c"]["1.0"]["spread"][-1])
_cut = N["fig3c_cut"]; assert min(_cut["coverage"].values()) > 0.98, _cut["coverage"]   # "more than 98%" at each size
_sh = max(abs(x - y) for c_ in ("0.95", "0.96", "0.97") for x, y in zip(_cut["alpha"][c_], _cut["alpha"]["0.98"])); assert _sh <= 0.13, _sh; add("IV.C exponent shift down to 95%", 0.13, _sh, 0.05)
assert set(int(k[1:-3]) for k in __import__("numpy").load(("../data/" if __import__("os").path.isdir("../data") else "../") + "k4_L16_m1_J2_0.6_0.9.npz").files if k.endswith("_K4")) == {1, 2, 3, 4, 5}   # Fig. 3(a) caption: sectors s0 <= 5
add("IV.C exponent t=1.5", 0.49, N["fig3c"]["1.5"]["alpha"], 0.02); add("IV.C exponent t=2", 1.92, N["fig3c"]["2.0"]["alpha"], 0.01)
canc = T["xzxz_cancellation_t0.5_s3"].values(); assert 0.025 <= min(canc) and max(canc) <= 0.065, canc
assert all(abs(v) < 1e-9 for v in T["Pxzxz_s1_theory"].values()), T["Pxzxz_s1_theory"]
add("IV.D nested term * L", -2, T["xzxz_C1_C2_times_L_L1e5_s3"][1], 0.002)
for L, a_, b_ in (("14", -1.24, 1.33), ("16", -1.28, 1.34), ("18", -1.31, 1.34)):
    add(f"IV.D a/L t=0.5 L={L}", a_, T["xzxz_regression"]["0.5"][L]["a_over_L"], 0.01); add(f"IV.D b t=0.5 L={L}", b_, T["xzxz_regression"]["0.5"][L]["b"], 0.01)
assert max(T["xzxz_regression"]["0.5"][L]["rms_over_range"] for L in ("14", "16", "18")) <= 0.0055
assert all(T["xzxz_regression"]["1.0"][L]["rms_over_range"] <= 0.03 for L in ("14", "16", "18"))
add("IV.D b t=0 fit", 0.26, N["fig4"]["0.0"]["b"], 0.02)
import numpy as _np
_x = _np.array([s * (s + 1) for s in N["fig4"]["0.0"]["s0"]], float)
add("IV.D b t=0 closed form", 0.25, _np.polyfit(_x, 32 / 15 * _x * (_x - 2) / 16**2, 1)[0], 0.02); add("IV.D a t=1", -0.3, T["xzxz_regression"]["1.0"]["16"]["a_over_L"], 0.1); add("IV.D b t=1", 1.8, T["xzxz_regression"]["1.0"]["16"]["b"], 0.02)
_u = lambda k, L: N[k]["unresolved_sz"][str(L)]["between"]
rnd = lambda where, printed, computed, nd=0: add(where, printed, round(computed, nd), 1e-9)   # printed value must equal the rounded computed one
rnd("IV.E variance ladder/chain L=10 (%)", 4, 100 * (_u("ladder_extra", 10) / _u("text", 10) - 1))
assert all(abs(_u("ladder_extra", L) / _u("text", L) - 1) < 0.01 for L in (12, 14, 16))
for _L, _e in ((10, 18), (16, 5)): rnd(f"IV.E variance excess L={_L} (%)", _e, 100 * (_u("text", _L) * _L * (_L - 1) / 2 - 1))
_c = N["spin1_extra"]["chaotic_m1"]["3"]
for _k, _i, _v in (("V", 0, 1.14e-2), ("X", 0, 1.49e-2), ("V", -1, 1.08e-3), ("X", -1, 1.23e-3)): add(f"App. F {_k} s0=3 endpoint", _v, _c[_k][_i], 0.005)
# worded ratios: each must hold both for the result files and for the endpoints as printed in the text and tables
_r = lambda k, q, i=-1: f1a[k][q][0] / f1a[k][q][i]
_ct = N["spin1_extra"]["control"]["3"]
for _what, _ok in (("IV.A s0=1 more than 4 and 8", lambda v, x: v > 4 and x > 8), ("Conclusion more than 7 and 9", lambda v, x: v > 7 and x > 9),
                   ("Conclusion about 20 and 30", lambda v, x: abs(v / 20 - 1) < 0.05 and abs(x / 30 - 1) < 0.05), ("Conclusion control 1.1 and 3", lambda v, x: round(v, 1) == 1.1 and round(x) == 3),
                   ("App. F control <2 and about 2.5", lambda v, x: v < 2 and abs(x / 2.5 - 1) < 0.05), ("App. F more than ten", lambda v, x: v > 10 and x > 10)):
    _data, _cells = {"IV.A s0=1 more than 4 and 8": ((_r(("chaotic", 1), "V"), _r(("chaotic", 1), "X")), (11 / 2.4, 14 / 1.7)),
                     "Conclusion more than 7 and 9": ((_r(("chaotic", 3), "V", 2), _r(("chaotic", 3), "X", 2)), (15 / 2.0, 16 / 1.7)),
                     "Conclusion about 20 and 30": ((_r(("chaotic", 3), "V"), _r(("chaotic", 3), "X")), (15 / 0.77, 16 / 0.52)),
                     "Conclusion control 1.1 and 3": ((_r(("integrable", 3), "V"), _r(("integrable", 3), "X")), (18 / 16, 27 / 8.8)),
                     "App. F control <2 and about 2.5": ((_ct["V"][0] / _ct["V"][-1], _ct["X"][0] / _ct["X"][-1]), (1.7e-2 / 9.7e-3, 2.9e-2 / 1.2e-2)),
                     "App. F more than ten": ((_c["V"][0] / _c["V"][-1], _c["X"][0] / _c["X"][-1]), (1.14 / 0.108, 1.49 / 0.123))}[_what]
    assert _ok(*_data) and _ok(*_cells), (_what, _data, _cells)
for _t, _h, _hp, _nd in (("0.5", 0.028, 0.0025, 4), ("1.0", 0.071, 0.021, 3), ("1.5", 0.046, 0.040, 3), ("2.0", 0.017, 0.032, 3)):
    rnd(f"IV.C spread L=18 t={_t}", _h, N["fig3c"][_t]["spread"][-1], 3); rnd(f"IV.C spread L=18 t={_t}, rotor removed", _hp, N["fig3c_rotor_removed"][_t][-1], _nd)
fm = T["xzxz_fixed_m_L18_s3"]; assert -0.1005 <= min(fm) and max(fm) <= -0.0945, fm
for L, r, bt in (("10", -9.2e-3, 2.6e-2), ("12", 3.7e-3, 1.7e-2), ("14", 7.9e-3, 1.2e-2), ("16", 7.5e-3, 0.87e-2)):
    add(f"IV.E r-1 L={L}", r, T["unresolved_sz"][L]["r_minus_1"]); add(f"IV.E between L={L}", bt, T["unresolved_sz"][L]["between"], 0.04)
add("IV.E cross L=10", 5.2e-2, T["unresolved_sz"]["10"]["cross"]); add("IV.E cross L=16", 2.7e-3, T["unresolved_sz"]["16"]["cross"])
g = [T["unresolved_sz"][L] for L in ("12", "14", "16")]
assert min(x["gap_ratio_min"] for x in g) >= 0.495 and max(x["gap_ratio_max"] for x in g) <= 0.565, [(x["gap_ratio_min"], x["gap_ratio_max"]) for x in g]
assert min(x["gap_ratio_control_min"] for x in g) >= 0.345 and max(x["gap_ratio_control_max"] for x in g) <= 0.435
Ld = N["ladder"]; l5 = {r["s0"]: r for r in Ld["fig5a"]}
add("IV.F ladder V L=12", 1.5e-2, l5[3]["V"][0]); add("IV.F ladder X L=12", 1.6e-2, l5[3]["X"][0])
add("IV.F ladder V L=16 / Table III", 1.7e-3, l5[3]["V"][-1]); add("IV.F ladder X L=16 / Table III", 1.7e-3, l5[3]["X"][-1])
add("Table III chain V", 2.0e-3, f1a["chaotic", 3]["V"][2]); add("Table III chain X", 1.7e-3, f1a["chaotic", 3]["X"][2])
add("IV.F ladder dev L=12", 3.0e-2, Ld["dev"]["12"]["3"]); add("IV.F ladder dev L=16 / Table III", 5.4e-3, Ld["dev"]["16"]["3"]); add("Table III chain dev", 7.1e-3, f1b["chaotic", 3]["dev"][2])
for L in ("12", "14", "16"):
    add(f"IV.F ladder mean energy change L={L} (min)", 3.4 / (2 * (int(L) - 1)), Ld["mu"][L]["min"], 1e-6); add(f"IV.F ladder mean energy change L={L} (max)", 3.4 / (2 * (int(L) - 1)), Ld["mu"][L]["max"], 1e-6)
add("Table III chain mean energy change at L=14", 3.2 / 26, T["table_rotor"]["14"]["min"], 1e-6)
assert 0.525 <= min(Ld["gap"]["16"]) and max(Ld["gap"]["16"]) <= 0.535, Ld["gap"]["16"]
g16 = T["unresolved_sz"]["16"]; assert 0.505 <= g16["gap_ratio_min"] and g16["gap_ratio_max"] <= 0.535, g16
add("Table III ladder a", -1.30, Ld["reg"]["16"]["0.5"]["a_over_L"], 0.01); add("Table III ladder b", 1.50, Ld["reg"]["16"]["0.5"]["b"], 0.01)
add("Table III chain a", -1.28, T["xzxz_regression"]["0.5"]["16"]["a_over_L"], 0.01); add("Table III chain b", 1.34, T["xzxz_regression"]["0.5"]["16"]["b"], 0.01)
assert max(Ld["reg"][L]["0.5"]["rms_over_range"] for L in ("14", "16")) <= 0.0035
assert abs(Ld["reg"]["16"]["0.5"]["a_over_L"] / T["xzxz_regression"]["0.5"]["16"]["a_over_L"] - 1) <= 0.025
add("IV.F slope ratio ladder/chain", 1.12, Ld["reg"]["16"]["0.5"]["b"] / T["xzxz_regression"]["0.5"]["16"]["b"], 0.01)
im, ic = Ld["imag_s1"]["16"], Ld["imag_s1_chain_L16"]
for i, (tt, h, hp, ch, chp) in enumerate((("0.5", 0.034, None, 0.033, 0.001), ("1", 0.077, 0.012, 0.074, 0.018), ("1.5", 0.052, 0.031, 0.045, 0.039))):
    add(f"IV.F ladder Im t={tt} H", h, im["H"][i]); add(f"IV.F chain Im t={tt} H", ch, ic["H"][i])
    if hp is not None: add(f"IV.F ladder Im t={tt} H'", hp, im["Hp"][i], 0.04)
    add(f"IV.F chain Im t={tt} H'", chp, ic["Hp"][i], 0.5 if chp < 0.005 else 0.03)
assert abs(im["Hp"][0]) < 1e-3
sd = Ld["single_diagonal_L16_s3"]; add("IV.F single-diagonal V", 1.2e-3, sd["V"], 0.04); add("IV.F single-diagonal X", 1.7e-3, sd["X"]); add("IV.F single-diagonal dev", 4.5e-3, sd["dev"])
X = N["ladder_extra"]
add("IV.F ladder L=18 V", 5.2e-4, X["L18_s3"]["V"]); add("IV.F ladder L=18 X", 5.3e-4, X["L18_s3"]["X"]); add("IV.F ladder L=18 dev", 2.0e-3, X["L18_s3"]["dev"]); add("IV.F ladder L=18 D0", 9996, X["L18_s3"]["D0"], 1e-9)
add("IV.F ladder zzzz exponent cov", 0.86, X["zzzz_s2"]["exp_cov"], 0.01); add("IV.F ladder zzzz exponent cross", 0.89, X["zzzz_s2"]["exp_cross"], 0.01)
add("IV.F ladder spread t=1 L=12", 0.104, X["spread"]["1.0"]["spread"][0]); add("IV.F ladder spread t=1 L=18", 0.076, X["spread"]["1.0"]["spread"][-1])
add("IV.F ladder spread exponent t=1.5", 0.49, X["spread"]["1.5"]["alpha"], 0.02); add("IV.F ladder spread exponent t=2", 1.82, X["spread"]["2.0"]["alpha"], 0.01)
assert all(X["spread"][k]["alpha"] >= X["spread"]["1.5"]["alpha"] and X["spread"][k]["alpha"] <= X["spread"]["2.0"]["alpha"] for k in X["spread"])
assert all(all(a > b for a, b in zip(v["spread"], v["spread"][1:])) for v in X["spread"].values())
assert all(-0.100 <= v <= -0.0945 for v in X["xzxz_fixed_m_L18_s3"])
for L, r, bt in (("10", -2.1e-2, 2.7e-2), ("12", 2.4e-3, 1.7e-2), ("14", 7.1e-3, 1.2e-2), ("16", 7.3e-3, 0.87e-2)):
    add(f"IV.F ladder unresolved r-1 L={L}", r, X["unresolved_sz"][L]["r_minus_1"]); add(f"IV.F ladder between L={L}", bt, X["unresolved_sz"][L]["between"])
    if L != "10": assert abs(X["unresolved_sz"][L]["between"] / T["unresolved_sz"][L]["between"] - 1) < 0.01
add("IV.F ladder crossing L=10", 6.9e-2, X["unresolved_sz"]["10"]["cross"]); add("IV.F ladder crossing L=16", 2.8e-3, X["unresolved_sz"]["16"]["cross"])
S = N["spin1"]; s6 = {r["s0"]: r for r in S["fig6a"]}
assert s6[2]["D0"][0] == 280 and s6[2]["D0"][-1] == 5500
add("IV.G spin-1 V L=8", 9.0e-3, s6[2]["V"][0]); add("IV.G spin-1 X L=8", 1.6e-2, s6[2]["X"][0]); add("IV.G spin-1 V L=11", 8.3e-4, s6[2]["V"][-1]); add("IV.G spin-1 X L=11", 1.3e-3, s6[2]["X"][-1], 0.04)
ex = [s6[s][k] for s in (1, 2, 3) for k in ("exp_V", "exp_X")]; add("IV.G spin-1 exponent min", 0.74, min(ex), 0.01); add("IV.G spin-1 exponent max", 0.87, max(ex), 0.01)
add("IV.G spin-1 dev L=8", 4.6e-2, S["dev"]["8"]["2"]); add("IV.G / conclusion spin-1 dev L=11", 5.5e-3, S["dev"]["11"]["2"])
assert all(0.525 <= g <= 0.545 for g in S["gap"]["11"])
add("IV.G spin-1 xzxz K4 L=11", 0.189, S["fig6b"]["xzxz"]["ED"][-1][1], 0.005)
for n, f in (("zzzz", -0.5), ("xzxz", 0.0), ("xxzz", -0.25), ("xzzx", -0.25)): assert abs(S["free_check_L400_s2"][n] - f) < 0.006
for sig, row in S["coeff_1overL_over_sigma_sigma1"].items():
    for n, f in (("xzxz", 1 / 2), ("xxzz", -1 / 6), ("xzzx", -1 / 3)): assert abs(row[n] - f) < 4e-4, (sig, n, row[n])
add("IV.G P_xzxz L (sigma=1, L=400)", -0.747, S["Pxzxz_times_L_L400"]["2"], 0.001); assert all(abs(v * 4 / 9 + 2 / 6) < 2e-3 for v in S["Pxzxz_times_L_L400"].values())
for s0, v in S["zzzz_L2_L400"].items(): add(f"IV.G zzzz 1/L^2 coefficient s={s0}", 2 * int(s0) * (int(s0) + 1) + 0.37, v, 0.002)
for L in ("8", "9", "10", "11"):
    add(f"IV.G spin-1 mean energy change L={L} (min)", 2.8 / (2 * (int(L) - 1)), S["mu"][L]["min"], 1e-6); add(f"IV.G spin-1 mean energy change L={L} (max)", 2.8 / (2 * (int(L) - 1)), S["mu"][L]["max"], 1e-6)
    add(f"IV.G spin-1 Jj L={L}", 2.8, S["mu"][L]["Jj"], 1e-9)
i1 = S["imag"]["11"]["1"]; add("IV.G spin-1 Im t=0.5 H", 0.144, i1["H"][0]); add("IV.G spin-1 Im t=0.5 H'", 0.011, i1["Hp"][0], 0.05); add("IV.G spin-1 Im t=1 H", 0.092, i1["H"][1]); add("IV.G spin-1 Im t=1 H'", 0.018, i1["Hp"][1], 0.03)
for L, v in (("8", 0.028), ("9", 0.017), ("10", 0.014), ("11", 0.011)): add(f"IV.G spin-1 residual t=0.5 L={L}", v, S["imag"][L]["1"]["Hp"][0], 0.05)
assert all(0.0065 <= S["imag"][L]["3"]["Hp"][0] <= 0.0085 for L in ("8", "9", "10", "11"))
assert all(abs(S["imag"][L]["3"]["H"][0]) < abs(S["imag"][L]["1"]["H"][0]) for L in ("8", "9", "10", "11")) and S["imag"]["8"]["3"]["H"][0] < 0 < S["imag"]["11"]["3"]["H"][0]
for L, v in (("9", 0.040), ("10", 0.031), ("11", 0.025)): add(f"IV.G spin-1 two-term rms L={L}", v, S["reg"][L]["rms_over_range"], 0.03)
add("IV.G spin-1 a", -0.27, S["reg"]["11"]["a_over_L"], 0.01); add("IV.G spin-1 b", 0.71, S["reg"]["11"]["b"], 0.01)
add("IV.G spin-1 two-term rms at t=0, L=11", 0.09, S["reg"]["11"]["rms_over_range_t0"], 0.05)
add("IV.G spin-1 two-term rms of theory at t=0, L=11", 0.07, S["reg_theory_t0"]["11"]["rms_over_range"], 0.03)
assert abs(S["reg_theory_t0"]["400"]["b"]) < 1e-3 < abs(S["reg_theory_t0"]["40"]["b"]) < abs(S["reg_theory_t0"]["11"]["b"])
E = N["spin1_extra"]; ct, ch = E["control"]["3"], E["chaotic_m1"]["3"]; iL = ct["L"].index(11)
assert ct["L"][0] == 8 and ch["L"] == [8, 9, 10, 11] and all(abs(a / b - 1) < 1e-9 for k in ("V", "X") for a, b in zip(ch[k], s6[3][k]))   # S^z=1 data agree with Fig. 6(a)
add("IV.G control V L=8", 1.7e-2, ct["V"][0]); add("IV.G control X L=8", 2.9e-2, ct["X"][0], 0.03); add("IV.G control V L=11", 9.7e-3, ct["V"][iL]); add("IV.G control X L=11", 1.2e-2, ct["X"][iL])
add("IV.G control dev L=11", 2.4e-2, ct["dev"][iL]); add("IV.G chaotic dev L=11", 6.0e-3, ch["dev"][3])
assert all(c > h for k in ("V", "X", "dev") for c, h in zip(ct[k], ch[k])) and all(c > h for k in ("V", "X") for c, h in zip(E["control"]["4"][k], E["chaotic_m1"]["4"][k]))
assert ct["L"] == [8, 9, 10, 11] and all(0.375 <= g < 0.395 for g in E["gap"]["control"]["11"][:4]); gc = [g for L in ("8", "9", "10") for g in E["gap"]["control"][L]]; assert 0.37 <= min(gc) and max(gc) <= 0.43 and round(min(gc), 2) == 0.37 and round(max(gc), 2) == 0.43
add("IV.G spin-1 zzzz exponent cov", 0.69, E["zzzz_s2"]["exp_cov"], 0.01); add("IV.G spin-1 zzzz exponent cross", 0.86, E["zzzz_s2"]["exp_cross"], 0.01)
add("IV.G spin-1 spread t=0.5 L=8", 0.36, E["spread"]["0.5"]["spread"][0]); add("IV.G spin-1 spread t=0.5 L=11", 0.26, E["spread"]["0.5"]["spread"][-1]); add("IV.G spin-1 spread t=1 L=8", 0.22, E["spread"]["1.0"]["spread"][0]); add("IV.G spin-1 spread t=1 L=11", 0.14, E["spread"]["1.0"]["spread"][-1])
assert all(v["L"] == [8, 9, 10, 11] and all(a > b for a, b in zip(v["spread"], v["spread"][1:])) for v in E["spread"].values())
assert all(min(E["spread"][t]["spread"]) > max(N["fig3c"][t]["spread"]) for t in ("0.5", "1.0"))
assert E["xzxz_fixed_m_s3"]["L"] == 11 and all(-0.0575 <= v <= -0.0545 for v in E["xzxz_fixed_m_s3"]["values"])
for L, r, bt in (("7", 2.1e-3, 3.5e-2), ("8", 1.3e-2, 2.4e-2), ("9", 1.3e-2, 1.8e-2), ("10", 1.2e-2, 1.4e-2)):
    add(f"IV.G spin-1 unresolved r-1 L={L}", r, E["unresolved_sz"][L]["r_minus_1"], 0.04); add(f"IV.G spin-1 between L={L}", bt, E["unresolved_sz"][L]["between"], 0.03)
add("IV.G spin-1 crossing L=7", 6.7e-2, E["unresolved_sz"]["7"]["cross"]); add("IV.G spin-1 crossing L=10", 5.3e-3, E["unresolved_sz"]["10"]["cross"])
add("IV.G spin-1 between s|m L=10", 7.6e-4, E["unresolved_sz"]["10"]["between_s_given_m"]); add("IV.G spin-1 predicted between L=10", 1.3e-2, E["between_theory"]["10"]["between"]); add("IV.G spin-1 predicted s|m L=10", 8.0e-4, E["between_theory"]["10"]["between_s_given_m"])
add("IV.G spin-1 between excess L=7", 0.27, E["unresolved_sz"]["7"]["between"] / E["between_theory"]["7"]["between"] - 1); add("IV.G spin-1 between excess L=10", 0.06, E["unresolved_sz"]["10"]["between"] / E["between_theory"]["10"]["between"] - 1, 0.08)
K = N["checks"]
add("IV.A raw covariance t=0 L=12", 1.6e-2, K["V_t0_s3"]["12"]["raw"]); add("IV.A raw covariance t=0 L=18", 8.0e-4, K["V_t0_s3"]["18"]["raw"]); add("IV.A detrended covariance t=0 L=12", 1.3e-2, K["V_t0_s3"]["12"]["detrended"]); add("IV.A detrended covariance t=0 L=18", 7.7e-4, K["V_t0_s3"]["18"]["detrended"])
assert all(v < 1e-13 for v in K["mu_identity_dev"].values()), K["mu_identity_dev"]          # Eq. (mu) is an identity for bilinear Hamiltonians
add("IV.G control mean energy change min", 0.140, K["mu_control_spin1"]["min"]); add("IV.G control mean energy change max", 0.159, K["mu_control_spin1"]["max"]); assert K["mu_control_spin1"]["L"] == 11
D = K["detrend_order"]; add("IV.A exponent, linear detrending", 0.59, D["exponent"]["1"], 0.01); add("IV.A exponent, quintic detrending", 0.80, D["exponent"]["5"], 0.01)
assert abs(D["exponent"]["3"] - T["zzzz_s2"]["exp_cov"]) < 1e-9 and [D[L]["D0"] for L in ("12", "14", "16", "18")] == T["zzzz_s2"]["D0"]
for v in K["pairings_L2000"].values(): assert abs(v["first_times_L2_over_C"] + 4 / 3) < 2e-3 and abs(v["nested_times_L"] + 2) < 0.011, v   # Appendix B
bad = [(w, p, c) for w, p, c, tol in C if abs(p - c) > tol * max(abs(p), 1e-12)]
for w, p, c in bad: print("MISMATCH", w, "printed", p, "computed", c)
print(f"{len(C)} printed numbers compared with the result files, {len(bad)} mismatches; range assertions passed")
