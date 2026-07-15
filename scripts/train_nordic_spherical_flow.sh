#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"
DEVICE="${DEVICE:-cuda}"
SPHERICAL_FLOW_EPOCHS="${SPHERICAL_FLOW_EPOCHS:-15}"
SPHERICAL_FLOW_BATCH_SIZE="${SPHERICAL_FLOW_BATCH_SIZE:-32}"
SPHERICAL_FLOW_WORKERS="${SPHERICAL_FLOW_WORKERS:-4}"
SPHERICAL_FLOW_SAMPLES="${SPHERICAL_FLOW_SAMPLES:-64}"
SPHERICAL_FLOW_STEPS="${SPHERICAL_FLOW_STEPS:-80}"
MANIFEST="${NORDIC_SPHERICAL_FLOW_MANIFEST:-$PROJECT_DIR/data/nordic/nordic.spatial.jsonl}"
SPHERICAL_FLOW_ARTIFACT_DIR="${SPHERICAL_FLOW_ARTIFACT_DIR:-$PROJECT_DIR/artifacts/nordic}"
CHECKPOINT="$SPHERICAL_FLOW_ARTIFACT_DIR/nordic-spherical-flow-resnet18.pt"
REPORT="$SPHERICAL_FLOW_ARTIFACT_DIR/nordic-spherical-flow-test-report.json"

if [[ ! -s "$MANIFEST" ]]; then
  echo "Nordic manifest is missing: $MANIFEST" >&2
  exit 1
fi
source "$PROJECT_DIR/.venv/bin/activate"
pip install -e '.[train]'
mkdir -p "$SPHERICAL_FLOW_ARTIFACT_DIR"
python -m geoai.train_spherical_flow \
  --manifest "$MANIFEST" \
  --output "$CHECKPOINT" \
  --epochs "$SPHERICAL_FLOW_EPOCHS" \
  --batch-size "$SPHERICAL_FLOW_BATCH_SIZE" \
  --workers "$SPHERICAL_FLOW_WORKERS" \
  --validation-samples "$SPHERICAL_FLOW_SAMPLES" \
  --validation-steps "$SPHERICAL_FLOW_STEPS" \
  --device "$DEVICE"
python -m geoai.evaluate_spherical_flow \
  --checkpoint "$CHECKPOINT" \
  --manifest "$MANIFEST" \
  --samples "$SPHERICAL_FLOW_SAMPLES" \
  --steps "$SPHERICAL_FLOW_STEPS" \
  --output "$REPORT" \
  --device "$DEVICE"
