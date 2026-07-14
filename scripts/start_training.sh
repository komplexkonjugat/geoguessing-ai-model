#!/usr/bin/env bash
# Build a small, open-imagery country-classification baseline end-to-end.
# Usage:
#   export MAPILLARY_ACCESS_TOKEN='MLY|...'
#   bash scripts/start_training.sh
# Optional: DEVICE=cuda EPOCHS=10 IMAGES_PER_REGION=2000 bash scripts/start_training.sh

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

DEVICE="${DEVICE:-cpu}"
EPOCHS="${EPOCHS:-5}"
IMAGES_PER_REGION="${IMAGES_PER_REGION:-1000}"
MAPILLARY_PAUSE_SECONDS="${MAPILLARY_PAUSE_SECONDS:-0.25}"
MAPILLARY_TIMEOUT_SECONDS="${MAPILLARY_TIMEOUT_SECONDS:-60}"
BOUNDARIES="${BOUNDARIES:-$PROJECT_DIR/data/countries.geojson}"
VENV="$PROJECT_DIR/.venv"
NATURAL_EARTH_COUNTRIES_URL="https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"

if [[ -z "${MAPILLARY_ACCESS_TOKEN:-}" ]]; then
  echo "MAPILLARY_ACCESS_TOKEN is required. Export a newly rotated Mapillary client token first." >&2
  exit 1
fi

if [[ ! -f "$BOUNDARIES" ]]; then
  echo "==> Downloading Natural Earth country boundaries"
  mkdir -p "$(dirname "$BOUNDARIES")"
  temporary_boundaries="${BOUNDARIES}.download"
  curl --fail --location --retry 3 --output "$temporary_boundaries" "$NATURAL_EARTH_COUNTRIES_URL"
  mv "$temporary_boundaries" "$BOUNDARIES"
fi

if [[ ! -d "$VENV" ]]; then
  python3 -m venv "$VENV"
fi

source "$VENV/bin/activate"
pip install -e '.[train]'
mkdir -p data/images artifacts

# Name | bbox (min_lon,min_lat,max_lon,max_lat). These are deliberately bounded
# samples from four countries; expand with more diverse regions before judging quality.
REGIONS=(
  "stockholm|17.6,59.1,18.3,59.5"
  "berlin|13.1,52.3,13.7,52.7"
  "tokyo|139.5,35.5,139.9,35.9"
)

CURATED=()
for region in "${REGIONS[@]}"; do
  name="${region%%|*}"
  bbox="${region#*|}"
  raw="data/${name}.raw.jsonl"
  labelled="data/${name}.labelled.jsonl"
  downloaded="data/${name}.downloaded.jsonl"
  curated="data/${name}.curated.jsonl"

  if [[ -s "$curated" ]]; then
    echo "==> Reusing ${name} curated dataset"
    CURATED+=("$curated")
    continue
  fi

  echo "==> Collecting ${name}"
  if [[ ! -s "$raw" ]]; then
    geoai collect-mapillary \
      --bbox="$bbox" \
      --max-images "$IMAGES_PER_REGION" \
      --pause-seconds "$MAPILLARY_PAUSE_SECONDS" \
      --timeout-seconds "$MAPILLARY_TIMEOUT_SECONDS" \
      --output "$raw"
  fi
  if [[ ! -s "$labelled" ]]; then
    geoai label-countries --input "$raw" --boundaries "$BOUNDARIES" --output "$labelled"
  fi
  if [[ ! -s "$downloaded" ]]; then
    geoai download --input "$labelled" --images-dir data/images --output "$downloaded"
  fi
  geoai curate --input "$downloaded" --output "$curated" --max-per-country "$IMAGES_PER_REGION"
  CURATED+=("$curated")
done

MANIFEST="data/starter-world.curated.jsonl"
SPLIT_MANIFEST="data/starter-world.spatial.jsonl"
cat "${CURATED[@]}" > "$MANIFEST"
geoai resplit --input "$MANIFEST" --output "$SPLIT_MANIFEST" --cell-degrees 0.05

CHECKPOINT="artifacts/starter-country-resnet18.pt"
REPORT="artifacts/starter-spatial-test-report.json"
echo "==> Training on ${SPLIT_MANIFEST} (${DEVICE}, ${EPOCHS} epochs)"
python -m geoai.train \
  --manifest "$SPLIT_MANIFEST" \
  --output "$CHECKPOINT" \
  --epochs "$EPOCHS" \
  --device "$DEVICE"

echo "==> Evaluating held-out spatial test split"
python -m geoai.evaluate \
  --checkpoint "$CHECKPOINT" \
  --manifest "$SPLIT_MANIFEST" \
  --output "$REPORT" \
  --device "$DEVICE"

echo
echo "Training complete."
echo "Checkpoint: $CHECKPOINT"
echo "Report:     $REPORT"
