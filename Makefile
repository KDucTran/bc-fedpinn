.PHONY: install install-chain test smoke figures regime-a regime-b systems gas

PYTHON ?= python3

install:
	$(PYTHON) -m pip install -r requirements.txt
	$(PYTHON) -m pip install -e .

install-chain:
	$(PYTHON) -m pip install -r requirements-chain.txt

test:
	PYTHONPATH=src $(PYTHON) -m unittest discover -s tests -v

smoke:
	PYTHONPATH=src $(PYTHON) scripts/smoke_test.py --rounds 4 --sites 5 --seed 0

figures:
	PYTHONPATH=src $(PYTHON) scripts/reproduce_figures.py --logs-dir results/reference_logs --out-dir results/figures

regime-a:
	PYTHONPATH=src $(PYTHON) scripts/reproduce_regime_a.py --config configs/regime_a_pinn_compact.yaml

regime-b:
	PYTHONPATH=src $(PYTHON) scripts/reproduce_regime_b.py --config configs/regime_b_pinn_dualhead.yaml

systems:
	PYTHONPATH=src $(PYTHON) scripts/reproduce_systems_suite.py --config configs/regime_a_pinn_compact.yaml

gas:
	PYTHONPATH=src $(PYTHON) scripts/measure_evm_gas.py --contract contracts/PhysicsValidator.sol
