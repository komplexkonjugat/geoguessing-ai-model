from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from pathlib import Path

from PIL import Image

from .manifest import ImageRecord, with_split


def haversine_metres(a: ImageRecord, b: ImageRecord) -> float:
    radius = 6_371_000
    lat1, lon1, lat2, lon2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(h))


def average_hash(path: Path, size: int = 8) -> str:
    with Image.open(path) as image:
        pixels = image.convert("L").resize((size, size))
        getter = getattr(pixels, "get_flattened_data", pixels.getdata)
        values = list(getter())
    mean = sum(values) / len(values)
    return "".join("1" if value >= mean else "0" for value in values)


def hamming_distance(a: str, b: str) -> int:
    return sum(left != right for left, right in zip(a, b)) + abs(len(a) - len(b))


def hash_chunks(value: str, chunks: int = 5) -> list[str]:
    """Split an average hash into chunks for efficient near-duplicate lookup.

    With five chunks, hashes at Hamming distance four or less must share at
    least one untouched chunk. That lets us compare only plausible matches
    instead of every prior image in a large dataset.
    """
    return [value[index::chunks] for index in range(chunks)]


def curate(
    rows: list[ImageRecord], min_distance_metres: float, max_per_country: int, hash_distance: int = 4
) -> list[ImageRecord]:
    """Keep geographically and visually distinct records while balancing countries."""
    selected: list[ImageRecord] = []
    counts: Counter[str] = Counter()
    sequence_latest: dict[str, ImageRecord] = {}
    chunk_count = max(1, hash_distance + 1)
    hash_buckets: list[dict[str, list[str]]] = [dict() for _ in range(chunk_count)]
    for row in rows:
        if not row.country or not row.local_path or not Path(row.local_path).is_file():
            continue
        if counts[row.country] >= max_per_country:
            continue
        if row.sequence_id and row.sequence_id in sequence_latest:
            if haversine_metres(row, sequence_latest[row.sequence_id]) < min_distance_metres:
                continue
        fingerprint = row.perceptual_hash or average_hash(Path(row.local_path))
        candidates = {
            previous
            for index, chunk in enumerate(hash_chunks(fingerprint, chunk_count))
            for previous in hash_buckets[index].get(chunk, [])
        }
        if any(hamming_distance(fingerprint, previous) <= hash_distance for previous in candidates):
            continue
        row = replace(row, perceptual_hash=fingerprint)
        selected.append(row)
        for index, chunk in enumerate(hash_chunks(fingerprint, chunk_count)):
            hash_buckets[index].setdefault(chunk, []).append(fingerprint)
        counts[row.country] += 1
        if row.sequence_id:
            sequence_latest[row.sequence_id] = row
    return [with_split(row) for row in selected]
