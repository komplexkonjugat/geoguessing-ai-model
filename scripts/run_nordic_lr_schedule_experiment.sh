#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"

OUTPUT_DIR="${NORDIC_LR_EXPERIMENT_OUTPUT_DIR:-$PROJECT_DIR/artifacts/experiments/nordic-lr-schedule-four-way}"
SNAPSHOT_DIR="$OUTPUT_DIR/snapshot"
MANIFEST="$SNAPSHOT_DIR/spatial.jsonl"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${EXPERIMENT_BATCH_SIZE:-64}"
WORKERS="${EXPERIMENT_WORKERS:-16}"
MAXIMUM_EPOCHS="${EXPERIMENT_MAXIMUM_EPOCHS:-200}"
VALIDATION_SAMPLES="${EXPERIMENT_VALIDATION_SAMPLES:-64}"
VALIDATION_STEPS="${EXPERIMENT_VALIDATION_STEPS:-80}"

mkdir -p "$OUTPUT_DIR"
if [[ ! -s "$MANIFEST" ]]; then
  python -m geoai.snapshot_nordic \
    --regions-dir "$PROJECT_DIR/data/nordic/regions" \
    --regions-file "$PROJECT_DIR/configs/nordic-expanded-regions.tsv" \
    --output-dir "$SNAPSHOT_DIR" \
    --min-distance-metres 75 \
    --max-per-country 8000 \
    --cell-degrees 0.05
fi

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
  "${RESUME[@]}"
