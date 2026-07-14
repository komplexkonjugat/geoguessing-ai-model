from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import requests

from .countries import CountryIndex
from .curate import curate
from .manifest import read_jsonl, with_split, write_jsonl
from .mapillary import discover_images, hydrate_images, parse_bbox, relabel


def collect(args: argparse.Namespace) -> None:
    token = os.environ.get("MAPILLARY_ACCESS_TOKEN")
    if not token:
        raise SystemExit("MAPILLARY_ACCESS_TOKEN is required; do not commit it.")
    parse_bbox(args.bbox)
    output = Path(args.output)
    candidates_path = output.with_name(f"{output.stem}.candidates.jsonl")
    partial_path = output.with_name(f"{output.name}.partial")
    if candidates_path.exists():
        candidates = list(read_jsonl(candidates_path))
        print(f"resuming from {len(candidates)} cached Mapillary candidate IDs")
    else:
        candidates = discover_images(token, args.bbox, args.max_images, args.pause_seconds, args.timeout_seconds)
        write_jsonl(candidates_path, candidates)
        print(f"selected {len(candidates)} unique image IDs; fetching thumbnail metadata")

    completed = list(read_jsonl(partial_path))
    completed_ids = {row.image_id for row in completed}
    remaining = [row for row in candidates if row.image_id not in completed_ids]
    if completed:
        print(f"resuming metadata hydration at {len(completed)}/{len(candidates)} image IDs")
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    with partial_path.open("a", encoding="utf-8") as handle:
        for row in hydrate_images(
            token, remaining, args.pause_seconds, args.timeout_seconds, completed_count=len(completed)
        ):
            handle.write(json.dumps(asdict(row), sort_keys=True) + "\n")
            handle.flush()
    partial_path.replace(output)
    print(f"wrote {sum(1 for _ in read_jsonl(output))} Mapillary candidates to {output}")


def label(args: argparse.Namespace) -> None:
    countries = CountryIndex.from_geojson(Path(args.boundaries), args.country_property)
    labelled = []
    unmatched = 0
    for row in read_jsonl(Path(args.input)):
        # Region configuration is authoritative for curated collection regions.
        # This also avoids Natural Earth's ISO_A2=-99 placeholder for Norway.
        country = args.country_override or countries.lookup(row.lon, row.lat)
        if country:
            labelled.append(relabel(row, country, args.region))
        else:
            unmatched += 1
    write_jsonl(Path(args.output), labelled)
    print(f"wrote {len(labelled)} labelled rows; {unmatched} were outside country polygons")


def download(args: argparse.Namespace) -> None:
    destination = Path(args.images_dir)
    destination.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    rows = []
    skipped = 0
    for number, row in enumerate(read_jsonl(Path(args.input)), start=1):
        suffix = ".jpg"
        filename = destination / f"{row.source}-{row.image_id}{suffix}"
        if not filename.exists():
            temporary = filename.with_suffix(f"{suffix}.part")
            try:
                response = None
                for attempt in range(4):
                    try:
                        response = session.get(row.image_url, stream=True, timeout=60)
                    except requests.RequestException:
                        if attempt < 3:
                            time.sleep(2**attempt)
                            continue
                        raise
                    if response.ok or response.status_code not in {429, 500, 502, 503, 504}:
                        break
                    if attempt < 3:
                        time.sleep(2**attempt)
                if response is None or not response.ok:
                    raise requests.RequestException(f"HTTP {response.status_code if response else 'no response'}")
                with temporary.open("wb") as output:
                    shutil.copyfileobj(response.raw, output)
                temporary.replace(filename)
                time.sleep(args.pause_seconds)
            except requests.RequestException as error:
                temporary.unlink(missing_ok=True)
                skipped += 1
                if skipped <= 3:
                    print(f"skipping image download {row.image_id}: {error}")
                continue
        rows.append(replace(row, local_path=str(filename)))
        if number % 100 == 0:
            print(f"downloaded {number} images")
    write_jsonl(Path(args.output), rows)
    print(f"wrote {len(rows)} downloaded rows to {args.output}; skipped {skipped}")


def curate_command(args: argparse.Namespace) -> None:
    rows = list(read_jsonl(Path(args.input)))
    selected = curate(rows, args.min_distance_metres, args.max_per_country, args.hash_distance)
    write_jsonl(Path(args.output), selected)
    print(f"kept {len(selected)} of {len(rows)} rows in {args.output}")


def resplit(args: argparse.Namespace) -> None:
    rows = [with_split(row, args.cell_degrees) for row in read_jsonl(Path(args.input))]
    write_jsonl(Path(args.output), rows)
    from collections import Counter

    print(f"wrote {len(rows)} rows to {args.output}; splits={dict(Counter(row.split for row in rows))}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Open-imagery geolocation dataset tooling")
    commands = parser.add_subparsers(dest="command", required=True)

    collect_parser = commands.add_parser("collect-mapillary", help="collect a bounded Mapillary manifest")
    collect_parser.add_argument("--bbox", required=True, help="min_lon,min_lat,max_lon,max_lat")
    collect_parser.add_argument("--max-images", type=int, default=1000)
    collect_parser.add_argument("--pause-seconds", type=float, default=0.25)
    collect_parser.add_argument("--timeout-seconds", type=float, default=60)
    collect_parser.add_argument("--output", required=True)
    collect_parser.set_defaults(handler=collect)

    label_parser = commands.add_parser("label-countries", help="label coordinates using offline GeoJSON")
    label_parser.add_argument("--input", required=True)
    label_parser.add_argument("--boundaries", required=True)
    label_parser.add_argument("--country-property", default="ISO_A2")
    label_parser.add_argument("--country-override", help="known ISO country for an intentionally bounded collection region")
    label_parser.add_argument("--region", help="optional source-region label, e.g. stockholm or helsinki")
    label_parser.add_argument("--output", required=True)
    label_parser.set_defaults(handler=label)

    download_parser = commands.add_parser("download", help="download images already listed in a manifest")
    download_parser.add_argument("--input", required=True)
    download_parser.add_argument("--images-dir", required=True)
    download_parser.add_argument("--output", required=True)
    download_parser.add_argument("--pause-seconds", type=float, default=0.1)
    download_parser.set_defaults(handler=download)

    curate_parser = commands.add_parser("curate", help="remove nearby/near-duplicate images and create spatial splits")
    curate_parser.add_argument("--input", required=True)
    curate_parser.add_argument("--output", required=True)
    curate_parser.add_argument("--min-distance-metres", type=float, default=75)
    curate_parser.add_argument("--max-per-country", type=int, default=2000)
    curate_parser.add_argument("--hash-distance", type=int, default=4)
    curate_parser.set_defaults(handler=curate_command)

    resplit_parser = commands.add_parser("resplit", help="assign fresh deterministic spatial train/validation/test splits")
    resplit_parser.add_argument("--input", required=True)
    resplit_parser.add_argument("--output", required=True)
    resplit_parser.add_argument("--cell-degrees", type=float, default=0.05)
    resplit_parser.set_defaults(handler=resplit)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
