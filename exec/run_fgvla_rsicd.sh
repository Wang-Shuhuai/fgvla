#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

CARD="${CARD:-0,1,2,3}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EPOCHS="${EPOCHS:-10}"
BS_TRAIN="${BS_TRAIN:-128}"
BS_TEST="${BS_TEST:-128}"
OUT="${OUT:-outputs/rsicd_fgvla}"

echo "[FGVLA] preparing RSICD data"
"$PYTHON_BIN" scripts/prepare_four_datasets.py --datasets rsicd

echo "[FGVLA] training RSICD on CARD=$CARD NUM_GPUS=$NUM_GPUS EPOCHS=$EPOCHS OUT=$OUT"
CUDA_VISIBLE_DEVICES="$CARD" PYTHONUNBUFFERED=1 "$PYTHON_BIN" scripts/run_dataset.py \
  --dataset rsicd \
  --output-dir "$OUT" \
  --epochs "$EPOCHS" \
  --batch-size-train "$BS_TRAIN" \
  --batch-size-test "$BS_TEST"
echo "[FGVLA] finished"
