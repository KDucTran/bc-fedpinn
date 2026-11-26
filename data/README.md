# PulseDB VitalDB Dataset Setup

BC-FedPINN evaluates subject-disjoint federated learning on the publicly curated **PulseDB** dataset introduced by Wang et al. (*Frontiers in Digital Health*, 2023, `10.3389/fdgth.2022.1090854`).

## Expected Files in `data/`

Place the following two MATLAB v7.3 (`.mat`) subset files inside this `data/` directory:

1. `VitalDB_Train_Subset.mat` — `465,480` cleaned 10-second segments (`125 Hz`, `L = 1250` samples across `[PPG, ECG, ABP]`) from `1,293` surgical patients.
2. `VitalDB_AAMI_Test_Subset.mat` — `666` held-out test segments across `116` subject-disjoint surgical patients satisfying ANSI/AAMI/ISO 81060-2 blood-pressure distribution requirements.

## Option A: Automated Download via Kaggle CLI

Configure your `~/.kaggle/kaggle.json` API token, then run:

```bash
bash scripts/download_pulsedb.sh
```

## Option B: Official PulseDB Repository Generation

Follow the official instructions at <https://github.com/pulselabteam/PulseDB> (`Generate_Subsets.m`) to generate the VitalDB training and AAMI test subsets, then copy or symlink them into `data/`.

## Running Without PulseDB (Synthetic Smoke Test)

To verify the entire federated Windkessel PINN pipeline, smart-contract gate, and MAD schedules in ~15 seconds without downloading multi-gigabyte `.mat` archives, run:

```bash
make smoke
```
