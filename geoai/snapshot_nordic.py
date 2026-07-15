from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

from .curate import curate
from .manifest import read_jsonl, with_split, write_jsonl


def _configured_regions(path: Path) -> list[str]:
    regions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        regions.append(line.split("\t", 1)[0])
    return regions


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_snapshot(
    regions_dir: Path,
    regions_file: Path,
    output_dir: Path,
    *,
    min_distance_metres: float,
    max_per_country: int,
    cell_degrees: float,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    configured = _configured_regions(regions_file)
    sources = []
    rows = []
    for region in configured:
        manifest = regions_dir / region / "downloaded.jsonl"
        if not manifest.is_file() or manifest.stat().st_size == 0:
            continue
        region_rows = list(read_jsonl(manifest))
        if not region_rows or not all(row.local_path and Path(row.local_path).is_file() for row in region_rows):
            continue
        sources.append((region, manifest, len(region_rows)))
        rows.extend(region_rows)
    if not sources:
        raise ValueError("no complete downloaded region manifests were found")

    combined_path = output_dir / "downloaded.jsonl"
    curated_path = output_dir / "curated.jsonl"
    manifest_path = output_dir / "spatial.jsonl"
    write_jsonl(combined_path, rows)
    curated = curate(rows, min_distance_metres, max_per_country)
    split_rows = [with_split(row, cell_degrees) for row in curated]
    write_jsonl(curated_path, curated)
    write_jsonl(manifest_path, split_rows)

    metadata = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "regions_file": str(regions_file.resolve()),
        "source_regions": [region for region, _, _ in sources],
        "source_manifests": [
            {"region": region, "path": str(path.resolve()), "rows": count}
            for region, path, count in sources
        ],
        "downloaded_rows": len(rows),
        "curated_rows": len(split_rows),
        "countries": dict(Counter(row.country or "unknown" for row in split_rows)),
        "splits": dict(Counter(row.split or "unknown" for row in split_rows)),
        "min_distance_metres": min_distance_metres,
        "max_per_country": max_per_country,
        "cell_degrees": cell_degrees,
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": _sha256(manifest_path),
    }
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze completed Nordic region downloads")
    parser.add_argument("--regions-dir", required=True)
    parser.add_argument("--regions-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-distance-metres", type=float, default=75.0)
    parser.add_argument("--max-per-country", type=int, default=8000)
    parser.add_argument("--cell-degrees", type=float, default=0.05)
    args = parser.parse_args()
    if args.min_distance_metres < 0 or args.max_per_country < 1 or args.cell_degrees <= 0:
        raise SystemExit("snapshot curation and split values are invalid")
    metadata = create_snapshot(
        Path(args.regions_dir),
        Path(args.regions_file),
        Path(args.output_dir),
        min_distance_metres=args.min_distance_metres,
        max_per_country=args.max_per_country,
        cell_degrees=args.cell_degrees,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
