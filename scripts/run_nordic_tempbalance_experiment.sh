#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"

OUTPUT_DIR="${NORDIC_TEMPBALANCE_OUTPUT_DIR:-$PROJECT_DIR/artifacts/experiments/nordic-tempbalance-plateau-four-way}"
SOURCE_EXPERIMENT_DIR="${NORDIC_SOURCE_EXPERIMENT_DIR:-$PROJECT_DIR/artifacts/experiments/nordic-lr-schedule-four-way}"
MANIFEST="$SOURCE_EXPERIMENT_DIR/snapshot/spatial.jsonl"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${EXPERIMENT_BATCH_SIZE:-64}"
WORKERS="${EXPERIMENT_WORKERS:-16}"
MAXIMUM_EPOCHS="${EXPERIMENT_MAXIMUM_EPOCHS:-200}"
VALIDATION_SAMPLES="${EXPERIMENT_VALIDATION_SAMPLES:-64}"
VALIDATION_STEPS="${EXPERIMENT_VALIDATION_STEPS:-80}"

if [[ ! -s "$MANIFEST" ]]; then
  echo "source experiment manifest does not exist: $MANIFEST" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
RESUME=()
if [[ -s "$OUTPUT_DIR/experiment-state.pt" ]]; then
  RESUME=(--resume)
fi

exec python -m geoai.compare_lr_schedules \
  --manifest "$MANIFEST" \
  --output-dir "$OUTPUT_DIR" \
  --device "$DEVICE" \
  --batch-size "$BATCH_SIZE" \
  --workers "$WORKERS" \
  --maximum-epochs "$MAXIMUM_EPOCHS" \
  --validation-samples "$VALIDATION_SAMPLES" \
  --validation-steps "$VALIDATION_STEPS" \
  --scheduler tempbalance-plateau \
  --scheduled-encoder-learning-rate 3e-4 \
  --scheduled-flow-learning-rate 3e-4 \
  --tempbalance-minimum-ratio 0.5 \
  --tempbalance-maximum-ratio 1.5 \
  --tempbalance-minimum-eigenvalues 50 \
  "${RESUME[@]}"
