#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
source "$PROJECT_DIR/.venv/bin/activate"

OUTPUT_DIR="${NORDIC_FIXED_TEMPBALANCE_OUTPUT_DIR:-$PROJECT_DIR/artifacts/experiments/nordic-fixed-tempbalance-four-way}"
SNAPSHOT_DIR="$OUTPUT_DIR/snapshot"
SNAPSHOT_BUILD_DIR="$OUTPUT_DIR/snapshot-building"
MANIFEST="$SNAPSHOT_DIR/spatial.jsonl"
DEVICE="${DEVICE:-cuda}"
BATCH_SIZE="${EXPERIMENT_BATCH_SIZE:-64}"
WORKERS="${EXPERIMENT_WORKERS:-16}"
MAXIMUM_EPOCHS="${EXPERIMENT_MAXIMUM_EPOCHS:-200}"
VALIDATION_SAMPLES="${EXPERIMENT_VALIDATION_SAMPLES:-64}"
VALIDATION_STEPS="${EXPERIMENT_VALIDATION_STEPS:-80}"

mkdir -p "$OUTPUT_DIR"
exec 9>"$OUTPUT_DIR/experiment.lock"
if ! flock -n 9; then
  echo "experiment launcher is already running for: $OUTPUT_DIR" >&2
  exit 1
fi
if [[ ! -s "$MANIFEST" ]]; then
  if [[ -e "$SNAPSHOT_DIR" ]]; then
    echo "incomplete experiment snapshot exists: $SNAPSHOT_DIR" >&2
    exit 1
  fi
  if [[ -e "$SNAPSHOT_BUILD_DIR" ]]; then
    echo "incomplete snapshot build exists: $SNAPSHOT_BUILD_DIR" >&2
    exit 1
  fi
  python -m geoai.snapshot_nordic \
    --regions-dir "$PROJECT_DIR/data/nordic/regions" \
    --regions-file "$PROJECT_DIR/configs/nordic-expanded-regions.tsv" \
    --output-dir "$SNAPSHOT_BUILD_DIR" \
    --min-distance-metres 75 \
    --max-per-country 8000 \
    --cell-degrees 0.05
  mv "$SNAPSHOT_BUILD_DIR" "$SNAPSHOT_DIR"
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
  --scheduler tempbalance \
  --coordinate-learning-rate 3e-4 \
  --encoder-learning-rate 1e-5 \
  --flow-learning-rate 3e-4 \
  --scheduled-coordinate-learning-rate 3e-4 \
  --scheduled-encoder-learning-rate 1e-5 \
  --scheduled-flow-learning-rate 3e-4 \
  --tempbalance-minimum-ratio 0.5 \
  --tempbalance-maximum-ratio 1.5 \
  --tempbalance-minimum-eigenvalues 50 \
  "${RESUME[@]}"
