#!/usr/bin/env bash
# Resumable Nordic country-classifier pipeline. Safe to rerun after interruption.
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

DEVICE="${DEVICE:-cuda}"
NORDIC_EPOCHS="${NORDIC_EPOCHS:-15}"
NORDIC_IMAGES_PER_REGION="${NORDIC_IMAGES_PER_REGION:-1000}"
NORDIC_IMAGES_PER_COUNTRY="${NORDIC_IMAGES_PER_COUNTRY:-4000}"
NORDIC_RELABEL="${NORDIC_RELABEL:-0}"
NORDIC_RECURATE="${NORDIC_RECURATE:-0}"
MAPILLARY_PAUSE_SECONDS="${MAPILLARY_PAUSE_SECONDS:-0.25}"
MAPILLARY_TIMEOUT_SECONDS="${MAPILLARY_TIMEOUT_SECONDS:-60}"
DATA_DIR="${NORDIC_DATA_DIR:-$PROJECT_DIR/data/nordic}"
ARTIFACT_DIR="${NORDIC_ARTIFACT_DIR:-$PROJECT_DIR/artifacts/nordic}"
BOUNDARIES="${BOUNDARIES:-$PROJECT_DIR/data/countries.geojson}"
REGIONS_FILE="${NORDIC_REGIONS_FILE:-$PROJECT_DIR/configs/nordic-regions.tsv}"
VENV="$PROJECT_DIR/.venv"
NATURAL_EARTH_COUNTRIES_URL="https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_admin_0_countries.geojson"

if [[ -z "${MAPILLARY_ACCESS_TOKEN:-}" ]]; then
  echo "MAPILLARY_ACCESS_TOKEN is required; set it in your shell or daemon environment file." >&2
  exit 1
fi
if [[ ! -f "$REGIONS_FILE" ]]; then
  echo "Nordic region file is missing: $REGIONS_FILE" >&2
  exit 1
fi
if [[ ! -f "$BOUNDARIES" ]]; then
  echo "==> Downloading Natural Earth country boundaries"
  mkdir -p "$(dirname "$BOUNDARIES")"
  curl --fail --location --retry 3 --output "${BOUNDARIES}.download" "$NATURAL_EARTH_COUNTRIES_URL"
  mv "${BOUNDARIES}.download" "$BOUNDARIES"
fi
if [[ ! -d "$VENV" ]]; then
  python3 -m venv "$VENV"
fi

source "$VENV/bin/activate"
pip install -e '.[train]'
mkdir -p "$DATA_DIR/regions" "$ARTIFACT_DIR"

DOWNLOADED=()
while IFS=$'\t' read -r name country bbox region_max_images; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  region_dir="$DATA_DIR/regions/$name"
  raw="$region_dir/raw.jsonl"
  labelled="$region_dir/labelled.jsonl"
  downloaded="$region_dir/downloaded.jsonl"
  mkdir -p "$region_dir"

  echo "==> Nordic region: $name ($country)"
  if [[ ! -s "$raw" ]]; then
    geoai collect-mapillary --bbox="$bbox" --max-images "${region_max_images:-$NORDIC_IMAGES_PER_REGION}" \
      --pause-seconds "$MAPILLARY_PAUSE_SECONDS" --timeout-seconds "$MAPILLARY_TIMEOUT_SECONDS" --output "$raw"
  fi
  if [[ "$NORDIC_RELABEL" == "1" || ! -s "$labelled" ]]; then
    geoai label-countries --input "$raw" --boundaries "$BOUNDARIES" --country-override "$country" --region "$name" --output "$labelled"
  fi
  if [[ ! -s "$downloaded" ]]; then
    geoai download --input "$labelled" --images-dir "$DATA_DIR/images" --output "$downloaded"
  fi
  DOWNLOADED+=("$downloaded")
done < "$REGIONS_FILE"

COMBINED="$DATA_DIR/nordic.downloaded.jsonl"
CURATED="$DATA_DIR/nordic.curated.jsonl"
SPLIT_MANIFEST="$DATA_DIR/nordic.spatial.jsonl"
CHECKPOINT="$ARTIFACT_DIR/nordic-country-resnet18.pt"
REPORT="$ARTIFACT_DIR/nordic-spatial-test-report.json"

cat "${DOWNLOADED[@]}" > "$COMBINED"
if [[ "$NORDIC_RECURATE" == "1" || ! -s "$CURATED" ]]; then
  echo "==> Balancing and spatially curating Nordic dataset"
  geoai curate --input "$COMBINED" --output "$CURATED" --min-distance-metres 75 \
    --max-per-country "$NORDIC_IMAGES_PER_COUNTRY"
fi
geoai resplit --input "$CURATED" --output "$SPLIT_MANIFEST" --cell-degrees 0.05

echo "==> Training Nordic model (${DEVICE}, ${NORDIC_EPOCHS} epochs)"
python -m geoai.train --manifest "$SPLIT_MANIFEST" --output "$CHECKPOINT" \
  --epochs "$NORDIC_EPOCHS" --device "$DEVICE"

echo "==> Evaluating held-out Nordic test split"
python -m geoai.evaluate --checkpoint "$CHECKPOINT" --manifest "$SPLIT_MANIFEST" \
  --output "$REPORT" --device "$DEVICE"

echo "Nordic training complete. Checkpoint: $CHECKPOINT"
