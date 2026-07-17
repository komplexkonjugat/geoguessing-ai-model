#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"

MANIFEST="${NORDIC_EXPERIMENT_MANIFEST:-$PROJECT_DIR/data/nordic/nordic.spatial.jsonl}"
OUTPUT_DIR="${NORDIC_EXPERIMENT_OUTPUT_DIR:-$PROJECT_DIR/artifacts/nordic-coordinate-experiment}"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${EXPERIMENT_BATCH_SIZE:-64}"
WORKERS="${EXPERIMENT_WORKERS:-16}"
MINIMUM_EPOCHS="${EXPERIMENT_MINIMUM_EPOCHS:-30}"
MAXIMUM_EPOCHS="${EXPERIMENT_MAXIMUM_EPOCHS:-100}"
VALIDATION_SAMPLES="${EXPERIMENT_VALIDATION_SAMPLES:-64}"
VALIDATION_STEPS="${EXPERIMENT_VALIDATION_STEPS:-80}"
LR_SCHEDULER="${EXPERIMENT_LR_SCHEDULER:-none}"
LR_REDUCTION_FACTOR="${EXPERIMENT_LR_REDUCTION_FACTOR:-0.3}"
LR_SCHEDULER_PATIENCE="${EXPERIMENT_LR_SCHEDULER_PATIENCE:-8}"
LR_SCHEDULER_THRESHOLD="${EXPERIMENT_LR_SCHEDULER_THRESHOLD:-0.005}"
LR_SCHEDULER_COOLDOWN="${EXPERIMENT_LR_SCHEDULER_COOLDOWN:-2}"
MINIMUM_LR_RATIO="${EXPERIMENT_MINIMUM_LR_RATIO:-0.01}"

if [[ ! -s "$MANIFEST" ]]; then
  echo "Experiment manifest is missing: $MANIFEST" >&2
  exit 1
fi

RESUME=()
if [[ -s "$OUTPUT_DIR/experiment-state.pt" ]]; then
  RESUME=(--resume)
fi

exec python -m geoai.compare_coordinate_models \
  --manifest "$MANIFEST" \
  --output-dir "$OUTPUT_DIR" \
  --device "$DEVICE" \
  --batch-size "$BATCH_SIZE" \
  --workers "$WORKERS" \
  --minimum-epochs "$MINIMUM_EPOCHS" \
  --maximum-epochs "$MAXIMUM_EPOCHS" \
  --validation-samples "$VALIDATION_SAMPLES" \
  --validation-steps "$VALIDATION_STEPS" \
  --lr-scheduler "$LR_SCHEDULER" \
  --lr-reduction-factor "$LR_REDUCTION_FACTOR" \
  --lr-scheduler-patience "$LR_SCHEDULER_PATIENCE" \
  --lr-scheduler-threshold "$LR_SCHEDULER_THRESHOLD" \
  --lr-scheduler-cooldown "$LR_SCHEDULER_COOLDOWN" \
  --minimum-lr-ratio "$MINIMUM_LR_RATIO" \
  "${RESUME[@]}"
