#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

CARD="${CARD:-0,1,2,3}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EPOCHS="${EPOCHS:-10}"
BS_TRAIN="${BS_TRAIN:-64}"
BS_TEST="${BS_TEST:-64}"
OUT="${OUT:-outputs/nwpu_fgvla}"

"$PYTHON_BIN" scripts/prepare_four_datasets.py --datasets nwpu
CUDA_VISIBLE_DEVICES="$CARD" "$PYTHON_BIN" scripts/run_dataset.py \
  --dataset nwpu \
  --output-dir "$OUT" \
  --epochs "$EPOCHS" \
  --batch-size-train "$BS_TRAIN" \
  --batch-size-test "$BS_TEST"
