# Full eigenstate thermalization with SU(2) symmetry: code and data

Code and result files for the manuscript

> H. Wakaura, *Full eigenstate thermalization with non-Abelian symmetry: spin-path free cumulants and their kinematic corrections*

They produce every figure and every number printed in the paper. The study tests fourth-order full ETH
for Hamiltonians with SU(2) symmetry by exact diagonalization: cycles of Wigner-Eckart reduced matrix
elements of a local spin operator are resolved by spin path, and their free-cumulant decomposition,
crossing terms and equal-time values are compared with group theory.

## Models

| name | Hamiltonian | sizes | selected by |
|---|---|---|---|
| chain | open spin-1/2 chain, J1 = 1, J2 = 0.6 / 0.9 on the two sublattices | L = 10-18 | default |
| control | uniform open spin-1/2 chain, J2 = 0 (integrable) | L = 12-16 | `J2=0,0` (arguments `0.0 0.0` for `eth_su2_pilot.py`) |
| xladder | open two-leg ladder with both diagonals | L = 10-18 | `MODEL=xladder` |
| ladder | the same with one diagonal | L = 12-16 | `MODEL=ladder` |
| spin-1 chain | open spin-1 chain, J1 = 1, 1.2, 0.8 with period three, J2 = 0.5 | L = 7-11 | `spin1.py` |
| spin-1 control | uniform open chain with the Takhtajan-Babujian Hamiltonian | L = 8-11 | `SPIN1=tb` with `spin1.py` |

Couplings are defined in `models.py` and `spin1.py`.

## Requirements

Python with numpy, scipy, matplotlib and sympy (`pip install -r requirements.txt`; the lower bounds there are untested).
Tested with Python 3.13.9, numpy 2.2.6, scipy 1.17.1, matplotlib 3.10.6, sympy 1.14.0 on macOS (Apple silicon).
On macOS the Accelerate BLAS can raise spurious floating-point warnings in matrix products; results are unaffected.

## Reproduction

Three tiers, cheapest first.

```bash
make figures       # about 20 s: figures, numbers and their comparison with the paper, from data/
make validate      # about 2 min: formulas against direct calculations in the full Hilbert space
make regen-small   # about 2 min: recompute the smallest result file of each family and compare with data/
```

`make figures` writes `paper/figures/fig1.pdf` to `fig6.pdf` and `paper/figures/numbers.json`, runs
`paper/check_numbers.py` (every number printed in the paper against `numbers.json`, with range assertions for
the qualitative statements), and compares `numbers.json` with `paper/reference_numbers.json`.

`make validate` runs

- `kin.py`: equal-time group theory (multiplet weights against exact counts, sector average of the local spin, closed-form
  1/L coefficients for on-site spins 1/2 to 3/2, the closed form of the product part of xzxz, corrections at typical spin);
- `mixed.py`: recoupling weights for mixed-component strings against a direct calculation at L = 10 (chain and ladder);
- `check_spin1.py`: the same at L = 6 for the spin-1 chain and its control;
- `order_n.py`: the sixth-order operator-valued cumulant against the sum over coincidence patterns, and the free limit at orders 4 and 6;
- `u1_check.py`: the product part of xyxy in an XXZ chain that conserves only the total S^z (L = 10, 12, 14);
- the self-checks of `eth_su2_pilot.py` and `eth_su2_k4.py` (quadruple sums at L = 8, Clebsch-Gordan ratios).

Recomputing all of `data/` takes several hours and up to about 40 GB of memory; the command for each file and
the measured run times are listed in [DATA.md](DATA.md).

## Files

| file | content |
|---|---|
| `models.py` | couplings of the spin-1/2 models |
| `eth_su2_pilot.py` | equal-time crossing and factorization sums in every S^z sector, resolved by spin |
| `eth_su2_k4.py` | spin-path-resolved fourth-order sums on a fine time grid (L <= 16) |
| `eth_su2_k4_big.py` | the same quantities with low memory use, wider spin range (L <= 18) |
| `eth_su2_k4_s0.py` | all spins including paths through s = 0 |
| `mixed.py` | recoupling weights for mixed-component strings; direct calculation in the full space |
| `kin.py` | equal-time group theory for on-site spin sigma |
| `order_n.py` | checks behind the statements at arbitrary order |
| `u1_check.py` | U(1) control for the residual in the product part |
| `spin1.py`, `check_spin1.py` | spin-1 chain and its integrable control; validation at L = 6 |
| `detrend_order.py` | sensitivity of the detrended covariance to the order of the polynomial removed |
| `moments.py` | spectral weights and mean energy change of the transitions between spin sectors |
| `paper/make_figures.py` | figures and `numbers.json` |
| `paper/check_numbers.py` | printed numbers against `numbers.json` |
| `compare.py` | entry-by-entry comparison of two result files |
| `data/` | result files (54 files, 4 MB) |

## Notes

- Result files hold sums over eigenstates, not eigenvectors, so they do not depend on eigenvector signs;
  the files recomputed by `make regen-small` agree with the shipped ones to 1e-8.
- Some shipped files do not contain the diagnostic entries `s*_gap` and `s*_mu` that the current code writes;
  `compare.py` compares the entries present in the shipped file.
- In the integrable controls, degeneracies inside a spin sector can make sums over distinct multiplets depend on
  the basis chosen by the eigensolver. The sizes checked by `make regen-small` reproduce to 1e-8; on another
  platform or BLAS a looser agreement is possible for these files.
- Energies and operator blocks at L = 18 (6.5 GB per model) are not included; `eth_su2_k4_big.py` writes them
  when run at L = 18.

## License

MIT, see [LICENSE](LICENSE).
