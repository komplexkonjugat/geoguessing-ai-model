from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator


@dataclass(frozen=True)
class ImageRecord:
    """A reproducible record of one source image and its derived training label."""

    image_id: str
    source: str
    image_url: str
    lat: float
    lon: float
    sequence_id: str | None = None
    captured_at: int | None = None
    country: str | None = None
    region: str | None = None
    author: str | None = None
    license: str | None = None
    local_path: str | None = None
    perceptual_hash: str | None = None
    split: str | None = None

    @classmethod
    def from_dict(cls, value: dict) -> "ImageRecord":
        allowed = {field: value.get(field) for field in cls.__dataclass_fields__}
        return cls(**allowed)


def read_jsonl(path: Path) -> Iterator[ImageRecord]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield ImageRecord.from_dict(json.loads(line))
            except (json.JSONDecodeError, TypeError) as error:
                raise ValueError(f"Invalid JSONL in {path}:{line_number}") from error


def write_jsonl(path: Path, rows: Iterable[ImageRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), sort_keys=True) + "\n")


def stable_fraction(*parts: str) -> float:
    digest = hashlib.sha256(":".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def grid_cell(lat: float, lon: float, cell_degrees: float) -> str:
    if cell_degrees <= 0:
        raise ValueError("cell_degrees must be positive")
    return f"{int((lat + 90) // cell_degrees)}:{int((lon + 180) // cell_degrees)}"


def assign_spatial_split(record: ImageRecord, cell_degrees: float = 0.25) -> str:
    """Assign all images in a grid cell to the same deterministic split."""
    cell = grid_cell(record.lat, record.lon, cell_degrees)
    value = stable_fraction(record.country or "unknown", cell)
    if value < 0.8:
        return "train"
    if value < 0.9:
        return "validation"
    return "test"


def with_split(record: ImageRecord, cell_degrees: float = 0.25) -> ImageRecord:
    return ImageRecord(**{**asdict(record), "split": assign_spatial_split(record, cell_degrees)})
