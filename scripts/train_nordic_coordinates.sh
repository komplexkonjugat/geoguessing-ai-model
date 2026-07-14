#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
DEVICE="${DEVICE:-cuda}"
COORD_EPOCHS="${COORD_EPOCHS:-15}"
COORD_BATCH_SIZE="${COORD_BATCH_SIZE:-32}"
COORD_WORKERS="${COORD_WORKERS:-4}"
MANIFEST="${NORDIC_COORD_MANIFEST:-$PROJECT_DIR/data/nordic/nordic.spatial.jsonl}"
COORD_ARTIFACT_DIR="${COORD_ARTIFACT_DIR:-$PROJECT_DIR/artifacts/nordic}"
CHECKPOINT="$COORD_ARTIFACT_DIR/nordic-coordinate-resnet18.pt"
REPORT="$COORD_ARTIFACT_DIR/nordic-coordinate-test-report.json"

if [[ ! -s "$MANIFEST" ]]; then
  echo "Nordic manifest is missing: $MANIFEST" >&2
  exit 1
fi
source "$PROJECT_DIR/.venv/bin/activate"
pip install -e '.[train]'
mkdir -p "$COORD_ARTIFACT_DIR"
python -m geoai.train_coordinates --manifest "$MANIFEST" --output "$CHECKPOINT" --epochs "$COORD_EPOCHS" --batch-size "$COORD_BATCH_SIZE" --workers "$COORD_WORKERS" --device "$DEVICE"
python -m geoai.evaluate_coordinates --checkpoint "$CHECKPOINT" --manifest "$MANIFEST" --output "$REPORT" --device "$DEVICE"
