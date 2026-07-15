#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ROOT_DIR="$(cd "$PROJECT_DIR/../.." && pwd)"
cd "$PROJECT_DIR"

CARD="${CARD:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MODE="${MODE:-all}"
DATASETS="${DATASETS:-rsicd rsitmd ucm nwpu}"
SEED="${SEED:-42}"
BS="${BS:-}"
TRAIN_NOISE_LEVEL="${TRAIN_NOISE_LEVEL:-0}"
TRAIN_NOISE_LEVELS="${TRAIN_NOISE_LEVELS:-0 1 2 3 4 5 6 7 8 9}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-}"
RECORD_ROOT="${RECORD_ROOT:-$ROOT_DIR/experiment_records/2024_FGVLA}"
RESET_RECORDS="${RESET_RECORDS:-0}"
RS5M_DISTRACTOR_ROOT="${RS5M_DISTRACTOR_ROOT:-$ROOT_DIR/../Dataset/rs5m_distractors}"
RSICD_VISUAL_DEGRADATION_ROOT="${RSICD_VISUAL_DEGRADATION_ROOT:-$ROOT_DIR/../Dataset/rsicd_visual_degradation_test}"

"$PYTHON_BIN" scripts/prepare_four_datasets.py --noise-levels $TRAIN_NOISE_LEVELS --seed "$SEED"

ARGS=(
  --mode "$MODE"
  --datasets $DATASETS
  --seed "$SEED"
  --train-noise-level "$TRAIN_NOISE_LEVEL"
  --train-noise-levels $TRAIN_NOISE_LEVELS
  --project-dir "$PROJECT_DIR"
  --record-root "$RECORD_ROOT"
  --rs5m-distractor-root "$RS5M_DISTRACTOR_ROOT"
  --rsicd-visual-degradation-root "$RSICD_VISUAL_DEGRADATION_ROOT"
)

if [ -n "$BS" ]; then
  ARGS+=(--batch-size "$BS")
fi

if [ -n "$CHECKPOINT_ROOT" ]; then
  ARGS+=(--checkpoint-root "$CHECKPOINT_ROOT")
fi

if [ "$RESET_RECORDS" = "1" ]; then
  ARGS+=(--reset-records)
fi

echo "[FGVLA] test suite mode=$MODE datasets=[$DATASETS] card=$CARD train_noise=nc$(printf "%02d" "$TRAIN_NOISE_LEVEL") train_noise_levels=[$TRAIN_NOISE_LEVELS] record_root=$RECORD_ROOT rs5m_root=$RS5M_DISTRACTOR_ROOT degradation_root=$RSICD_VISUAL_DEGRADATION_ROOT"
CUDA_VISIBLE_DEVICES="$CARD" "$PYTHON_BIN" tools/evaluate_fgvla_suite.py "${ARGS[@]}"
