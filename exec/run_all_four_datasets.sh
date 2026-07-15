#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

CARD="${CARD:-0,1,2,3}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EPOCHS="${EPOCHS:-10}"
DATASETS="${DATASETS:-rsicd rsitmd ucm nwpu}"
NOISE_LEVELS="${NOISE_LEVELS:-0 1 2 3 4 5 6 7 8 9}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"

"$PYTHON_BIN" scripts/prepare_four_datasets.py --noise-levels $NOISE_LEVELS

for DATASET in $DATASETS; do
  for LEVEL in $NOISE_LEVELS; do
    printf -v NOISE_TAG "nc%02d" "$LEVEL"

    if [ "$LEVEL" = "0" ]; then
      OUT="outputs/${DATASET}_fgvla"
      TRAIN_FILE="prepared_data/finetune/${DATASET}_train.json"
    else
      OUT="outputs/${DATASET}_fgvla_${NOISE_TAG}"
      TRAIN_FILE="prepared_data/finetune/${DATASET}_${NOISE_TAG}_train.json"
    fi

    if [ "$SKIP_EXISTING" = "1" ]; then
      if [ -f "$OUT/checkpoint_best.pth" ] || [ -f "$OUT/checkpoint_last.pth" ]; then
        echo "[FGVLA] skip dataset=$DATASET noise=$NOISE_TAG existing checkpoint in $OUT"
        continue
      fi
    fi

    BS_TRAIN=64
    BS_TEST=64
    if [ "$DATASET" = "rsicd" ] || [ "$DATASET" = "rsitmd" ]; then
      BS_TRAIN=128
      BS_TEST=128
    fi

    echo "[FGVLA] train dataset=$DATASET noise=$NOISE_TAG card=$CARD output=$OUT train_file=$TRAIN_FILE"
    CUDA_VISIBLE_DEVICES="$CARD" "$PYTHON_BIN" scripts/run_dataset.py \
      --dataset "$DATASET" \
      --train-file "$TRAIN_FILE" \
      --output-dir "$OUT" \
      --epochs "$EPOCHS" \
      --batch-size-train "$BS_TRAIN" \
      --batch-size-test "$BS_TEST"
  done
done
