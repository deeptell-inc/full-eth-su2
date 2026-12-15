PYTHON ?= python3
TMP ?= regen
RTOL ?= 1e-8
CMP = $(PYTHON) ../compare.py

.PHONY: all figures validate regen-small

all: figures validate

# Tier 1 (about a minute): figures and every number printed in the paper, from the shipped result files.
figures:
	mkdir -p paper/figures
	cd paper && $(PYTHON) make_figures.py && $(PYTHON) check_numbers.py && $(CMP) reference_numbers.json figures/numbers.json 1e-9

# Tier 2 (minutes): formulas against direct calculations in the full Hilbert space.
validate:
	mkdir -p $(TMP)
	$(PYTHON) kin.py
	$(PYTHON) mixed.py
	MODEL=xladder $(PYTHON) mixed.py
	$(PYTHON) check_spin1.py
	SPIN1=tb $(PYTHON) check_spin1.py
	$(PYTHON) order_n.py
	$(PYTHON) u1_check.py
	cd $(TMP) && $(PYTHON) ../eth_su2_pilot.py 8 && $(PYTHON) ../eth_su2_k4.py 10 1 8 3

# Tier 3a (minutes): recompute the smallest result file of each family and compare it with the shipped one.
# The complete list of commands, with run times, is in DATA.md.
regen-small:
	mkdir -p $(TMP)
	cd $(TMP) && $(PYTHON) ../eth_su2_pilot.py 10 && $(CMP) ../data/pilot_L10_J2_0.6_0.9.json pilot_L10_J2_0.6_0.9.json $(RTOL)
	cd $(TMP) && MODEL=xladder $(PYTHON) ../eth_su2_pilot.py 10 && $(CMP) ../data/pilot_L10_xladder.json pilot_L10_xladder.json $(RTOL)
	cd $(TMP) && $(PYTHON) ../spin1.py 8 pilot && $(CMP) ../data/pilot_L8_spin1.json pilot_L8_spin1.json $(RTOL)
	cd $(TMP) && $(PYTHON) ../moments.py 10 1 && $(CMP) ../data/moments_L10_m1.json moments_L10_m1.json $(RTOL)
	cd $(TMP) && $(PYTHON) ../eth_su2_k4.py 12 1 8 33 && $(CMP) ../data/k4_L12_m1_J2_0.6_0.9.npz k4_L12_m1_J2_0.6_0.9.npz $(RTOL)
	cd $(TMP) && $(PYTHON) ../eth_su2_k4_big.py 12 1 && $(CMP) ../data/k4big_L12_m1_J2_0.6_0.9.npz k4big_L12_m1_J2_0.6_0.9.npz $(RTOL)
	cd $(TMP) && $(PYTHON) ../eth_su2_k4_big.py 14 1 && $(CMP) ../data/k4big_L14_m1_J2_0.6_0.9.npz k4big_L14_m1_J2_0.6_0.9.npz $(RTOL)
	cd $(TMP) && J2=0,0 $(PYTHON) ../eth_su2_k4_big.py 12 1 && $(CMP) ../data/k4big_L12_m1_J2_0.0_0.0.npz k4big_L12_m1_J2_0.0_0.0.npz $(RTOL)
	cd $(TMP) && $(PYTHON) ../eth_su2_pilot.py 12 0.0 0.0 && $(CMP) ../data/pilot_L12_J2_0.0_0.0.json pilot_L12_J2_0.0_0.0.json $(RTOL)
	cd $(TMP) && SPIN1=tb $(PYTHON) ../spin1.py 9 m1 && $(CMP) ../data/k4big_L9_m1_spin1tb.npz k4big_L9_m1_spin1tb.npz $(RTOL)
	cd $(TMP) && MODEL=xladder $(PYTHON) ../eth_su2_k4_big.py 12 1 && $(CMP) ../data/k4big_L12_m1_xladder.npz k4big_L12_m1_xladder.npz $(RTOL)
	cd $(TMP) && $(PYTHON) ../eth_su2_k4_s0.py 12 && $(CMP) ../data/k4all_L12_J2_0.6_0.9.npz k4all_L12_J2_0.6_0.9.npz $(RTOL)
	cd $(TMP) && MODEL=ladder $(PYTHON) ../eth_su2_k4_s0.py 12 && $(CMP) ../data/k4all_L12_ladder.npz k4all_L12_ladder.npz $(RTOL)
	cd $(TMP) && MODEL=xladder $(PYTHON) ../eth_su2_k4_s0.py 12 && $(CMP) ../data/k4all_L12_xladder.npz k4all_L12_xladder.npz $(RTOL)
	cd $(TMP) && $(PYTHON) ../spin1.py 8 && $(CMP) ../data/k4all_L8_spin1.npz k4all_L8_spin1.npz $(RTOL)
	cd $(TMP) && $(PYTHON) ../spin1.py 9 m1 && $(CMP) ../data/k4big_L9_m1_spin1.npz k4big_L9_m1_spin1.npz $(RTOL)
