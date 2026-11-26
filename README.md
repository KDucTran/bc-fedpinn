# BC-FedPINN: Auditable Blockchain-Gated Federated Learning with Windkessel ODE Self-Consistency Verification

Official reproducibility repository for the manuscript:

> **Auditable Blockchain-Gated Federated Learning with Windkessel ODE Self-Consistency Verification for Data-Local Healthcare IoT**
> *Kim Duc Tran* — International Research Institute for Artificial Intelligence and Data Science (IAD), Dong-A University.

## Overview

**BC-FedPINN** couples local three-element arterial Windkessel physics-informed neural networks (PINNs) with deterministic Ethereum Virtual Machine (EVM) smart-contract admission control (`contracts/PhysicsValidator.sol`) and content-addressed off-chain storage for multi-hospital cuff-less blood pressure estimation from synchronized PPG and ECG waveforms.

This repository provides a clean, modular, deterministic implementation of all experimental pipelines evaluated in the paper:

1. **Regime A — `PINN-Compact` (`pinn_compact`, `89,637` exact parameters, `350.14 KiB` raw `float32`)**: Complete $S = 10$ multi-seed Byzantine evaluation, adversarial fraction and placement sweeps ($f \in \{1/5, 2/5\}$), MAD multiplier sensitivity ($k \in \{2, 3, 4\}$), parameter-space robust-aggregation baselines (`Krum`, coordinate-wise median, $\beta$-trimmed mean, `FedProx`, accuracy-only gate), and client scaling up to $K = 50$ hospitals.
2. **Regime B — `PINN-DualHead` (`pinn_dualhead`, `293,767` exact parameters, `1,147.53 KiB` raw `float32`)**: Extended 20- and 30-round evaluations reaching `18.75 mmHg` SBP MAE (`+90.0 pp` sign-flip discrimination) and `19.03 mmHg` (`+96.7 pp` label-flip discrimination) under the **All-Submissions Sliding Window** (`AllSubmissionsSchedule`, $W_r K = 25$), alongside the $S = 10$ **Accepted-Only Buffer ($W = 5$) Breakdown Diagnostic** (`AcceptedOnlySchedule`) proving Proposition 1.
3. **Deterministic EVM Smart Contract & Gas Profiler**: Exact `solc 0.8.24` bytecode compilation and `py-evm` gas measurement (`631,677` deploy gas; `140,139` `setThresholds` gas; `41,771` accept gas; `40,633` reject gas), mirroring live deployment on **BNB Smart Chain Testnet** (Chain ID `97`, Block `#114832590`, Contract `0x26fc6575F20438bF5a86B796D6E8C99E658a64D0`).

## Repository Structure

```text
bc-fedpinn/
├── configs/
│   ├── regime_a_pinn_compact.yaml      # Hyperparameters for Tables 3, 4, 5, 7, 8 (PINN-Compact)
│   └── regime_b_pinn_dualhead.yaml     # Hyperparameters for Table 6 & Figure 4 (PINN-DualHead)
├── contracts/
│   └── PhysicsValidator.sol            # Solidity ^0.8.19 fixed-point verification contract
├── data/
│   └── README.md                       # PulseDB VitalDB MAT v7.3 setup instructions
├── results/
│   ├── figures/                        # Output directory for regenerated vector PDF plots
│   └── reference_logs/                 # Verified empirical JSON/CSV audit logs from the paper
├── scripts/
│   ├── download_pulsedb.sh             # Kaggle CLI downloader for PulseDB subsets
│   ├── smoke_test.py                   # 15-second synthetic end-to-end test (no MAT files needed)
│   ├── reproduce_regime_a.py           # Reproduces Tables 3, 4, and 5 (S=10 multi-seed, PINN-Compact)
│   ├── reproduce_regime_b.py           # Reproduces Table 6 (All-Submissions vs Accepted-Only W=5, PINN-DualHead)
│   ├── reproduce_systems_suite.py      # Reproduces Tables 7 & 8 (Baselines & K=5..50 scaling)
│   ├── measure_evm_gas.py              # Reproduces Table 9 EVM gas figures on eth-tester
│   └── reproduce_figures.py            # Regenerates vector PDF plots from verified JSON/CSV logs
├── src/bc_fedpinn/                     # Core Python package (pure stats/schedules + PyTorch trainers)
└── tests/                              # Unit, Proposition-1 breakdown, & reference-log parity tests
```

## Quick Start (Zero Dataset Download Required)

### 1. Environment Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
make install
```

### 2. Run Unit Tests & Proposition-1 Verification (~2 seconds)

```bash
make test
```

### 3. Run Synthetic Federated Smoke Test (~15 seconds on CPU/GPU)

Verifies both `WindkesselPINNCompact` (`PINN-Compact`, `89,637` params) and `WindkesselPINNDualHead` (`PINN-DualHead`, `293,767` params), Windkessel finite-difference ODE residual evaluation, `MockBlockchain` fixed-point gating, and MAD calibration schedules (`AcceptedOnlySchedule` & `AllSubmissionsSchedule`) without requiring the multi-gigabyte PulseDB `.mat` archives:

```bash
make smoke
```

### 4. Regenerate Vector Figures from Verified Reference Logs (~3 seconds)

```bash
make figures
```

## Full Manuscript Reproduction on PulseDB VitalDB

Place `VitalDB_Train_Subset.mat` (`465,480` segments, `1,293` subjects) and `VitalDB_AAMI_Test_Subset.mat` (`666` segments, `116` unseen subjects) inside `data/` (see [`data/README.md`](data/README.md) or run `bash scripts/download_pulsedb.sh`).

| Manuscript Table / Figure | Architecture & Seed Count | Reproduction Command | Est. T4 GPU Time |
| :--- | :--- | :--- | :--- |
| **Tables 3, 4, 5** & **Fig. 3** (`PINN-Compact` Byzantine, $f$-sweep, $k$-ablation) | `pinn_compact`, $K=5$, $T=8$, $S=10$ seeds | `make regime-a` *(smoke: `python scripts/reproduce_regime_a.py --seeds 0 1`)* | ~3.5 hours full (`~5 min` for 2 seeds) |
| **Table 6 (Top/Mid)** & **Fig. 4(a,b)** (`PINN-DualHead` All-Submissions $W_r=5$) | `pinn_dualhead`, $K=5$, $T=30$ (or `--rounds 20`), `seed=0` | `make regime-b` | ~50 min per condition |
| **Table 6 (Bottom)** & **Fig. 4(c)** (Accepted-Only $W=5$ Lock-In Diagnostic) | `pinn_dualhead`, $K=5$, $T=20$, $S=10$ seeds | `python scripts/reproduce_regime_b.py --mode accepted_only_diagnostic` | ~5 hours |
| **Tables 7 & 8** & **Fig. 5(a)** (Krum/Median/Trimmed-Mean & $K \in \{5..50\}$) | `pinn_compact`, $S=10$ baselines / $S=3$ scaling | `make systems` | ~4 hours |
| **Table 9** & **Fig. 5(b)** (Deterministic EVM Gas Profile) | `solc 0.8.24` + `py-evm` (`eth-tester`) | `make install-chain && make gas` | ~10 seconds |

## License

Released under the [MIT License](LICENSE). PulseDB waveform subsets remain subject to the original licensing terms of Wang et al. (2023) and VitalDB.
