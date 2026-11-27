# Result files and how each is produced

Run the commands inside an empty working directory (for example `regen/`), with the scripts one level up;
each writes the file named in the first column to the current directory. Compare with the shipped file by
`python ../compare.py ../data/<file> <file>`.

Run times were measured on a 64 GB Apple-silicon machine shared with other jobs and are upper estimates;
"-" means under a minute or not recorded.

| file | command | run time |
|---|---|---|
| `pilot_L{10,12,14,16}_J2_0.6_0.9.json` | `python ../eth_su2_pilot.py L` | L=16: 5 min |
| `pilot_L{12,14,16}_J2_0.0_0.0.json` | `python ../eth_su2_pilot.py L 0.0 0.0` | L=16: 5 min |
| `pilot_L{10,12,14,16}_xladder.json` | `MODEL=xladder python ../eth_su2_pilot.py L` | L=16: 5 min |
| `pilot_L{7,8,9,10}_spin1.json` | `python ../spin1.py L pilot` | L=10: 3 min |
| `moments_L{10,12,14}_m1.json` | `python ../moments.py L 1` | - |
| `k4_L{12,14,16}_m1_J2_0.6_0.9.npz` | `python ../eth_su2_k4.py L 1 8 33` | L=16: 6 min |
| `k4big_L{12,14,16,18}_m1_J2_0.6_0.9.npz` | `python ../eth_su2_k4_big.py L 1` | L=16: 3 min; L=18: 2 h |
| `k4big_L{12,14,16}_m1_J2_0.0_0.0.npz` | `J2=0,0 python ../eth_su2_k4_big.py L 1` | - |
| `k4big_L{12,14,16,18}_m1_xladder.npz` | `MODEL=xladder python ../eth_su2_k4_big.py L 1` | L=16: 2 min; L=18: 3.5 h |
| `k4all_L{12,14,16}_J2_0.6_0.9.npz` | `python ../eth_su2_k4_s0.py L` | L=16: 6 min |
| `k4all_L{12,14,16}_ladder.npz` | `MODEL=ladder python ../eth_su2_k4_s0.py L` | L=16: 6 min |
| `k4all_L{12,14,16}_xladder.npz` | `MODEL=xladder python ../eth_su2_k4_s0.py L` | L=16: 5 min |
| `k4all_L{8,9,10,11}_spin1.npz` | `python ../spin1.py L` | L=10: 2 min; L=11: 56 min |
| `k4big_L{8,9,10,11}_m1_spin1.npz` | `python ../spin1.py L m1` | L=10: 1 min; L=11: 1.6 h |
| `k4big_L{8,9,10,11}_m1_spin1tb.npz` | `SPIN1=tb python ../spin1.py L m1` | L=10: 1 min; L=11: 1.6 h |
| `detrend_order.json` | `python ../detrend_order.py 12 14 16 18` (needs the `k4big` chain files and, for L = 18, `blocks_L18_m1.npz` in the working directory) | 2.5 h |

Memory: the L = 18 runs diagonalize a dense matrix of dimension 43758 and need roughly 30-40 GB (estimated, not
measured); the spin-1 runs at L = 11 use a matrix of dimension 24068 in the S^z = 1 sector. At L = 18,
`eth_su2_k4_big.py` also writes the energies and operator blocks (`blocks_L18_m1*.npz`, 6.5 GB).

The entries of the `.npz` files are named `s{s0}_{quantity}`, where `s0` is the spin of the starting sector:
`D0` (number of multiplets), `paths` (spin paths), `T`, `K4`, `X12` (path-resolved fourth-order sums at the times in `times`), `cov1`, `cov2` and `cov1r`, `cov2r`
(covariances before and after removal of the smooth energy dependence), `g2` (second cumulant), and, where present, `gap` (gap ratio) and `mu`
(mean energy change per unit of the Casimir difference).
