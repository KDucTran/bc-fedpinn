#!/usr/bin/env bash
set -euo pipefail

DATA_DIR="${1:-data}"
mkdir -p "${DATA_DIR}"

if ! command -v kaggle >/dev/null 2>&1; then
  echo "Error: 'kaggle' CLI not found. Install via 'pip install kaggle' and place API credentials at ~/.kaggle/kaggle.json." >&2
  exit 1
fi

echo "[1/2] Downloading PulseDB VitalDB subsets into ${DATA_DIR}..."
kaggle datasets download -d weinanwangrutgers/pulsedb-balanced-training-and-testing -p "${DATA_DIR}" --unzip

echo "[2/2] Checking expected MAT v7.3 files..."
ls -lh "${DATA_DIR}"/*.mat || echo "Verify VitalDB_Train_Subset.mat and VitalDB_AAMI_Test_Subset.mat names in ${DATA_DIR}/."
