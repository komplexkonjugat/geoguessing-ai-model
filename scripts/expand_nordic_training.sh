#!/usr/bin/env bash
# Large, resumable Nordic expansion. Existing downloads are reused; only new regions fetch imagery.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

# 25 city regions × 1,500 plus 16 rural regions × 800 adds roughly 50,000 candidates.
# Lower IMAGES_PER_REGION if Mapillary availability or disk capacity is limited.
IMAGES_PER_REGION="${NORDIC_EXPANSION_IMAGES_PER_REGION:-1500}"
ARTIFACT_DIR="${NORDIC_EXPANSION_ARTIFACT_DIR:-$PROJECT_DIR/artifacts/nordic-expanded}"
MANIFEST="$PROJECT_DIR/data/nordic/nordic.spatial.jsonl"

NORDIC_REGIONS_FILE="$PROJECT_DIR/configs/nordic-expanded-regions.tsv" \
NORDIC_IMAGES_PER_REGION="$IMAGES_PER_REGION" \
NORDIC_IMAGES_PER_COUNTRY="${NORDIC_EXPANSION_IMAGES_PER_COUNTRY:-8000}" \
NORDIC_RELABEL=1 \
NORDIC_RECURATE=1 \
NORDIC_ARTIFACT_DIR="$ARTIFACT_DIR" \
NORDIC_EPOCHS="${NORDIC_EPOCHS:-20}" \
bash "$PROJECT_DIR/scripts/start_nordic_training.sh"

NORDIC_COORD_MANIFEST="$MANIFEST" \
COORD_ARTIFACT_DIR="$ARTIFACT_DIR" \
COORD_EPOCHS="${COORD_EPOCHS:-20}" \
COORD_BATCH_SIZE="${COORD_BATCH_SIZE:-64}" \
COORD_WORKERS="${COORD_WORKERS:-3}" \
bash "$PROJECT_DIR/scripts/train_nordic_coordinates.sh"

echo "Nordic expansion complete. Models and reports: $ARTIFACT_DIR"
