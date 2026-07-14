from pathlib import Path

from geoai.cli import resplit
from geoai.manifest import ImageRecord, read_jsonl, write_jsonl


def test_resplit_writes_spatially_assigned_manifest(tmp_path: Path):
    source = tmp_path / "input.jsonl"
    target = tmp_path / "output.jsonl"
    write_jsonl(source, [ImageRecord("id", "source", "", 59.0, 18.0, country="SE")])

    class Args:
        input = str(source)
        output = str(target)
        cell_degrees = 0.05

    resplit(Args())
    assert next(read_jsonl(target)).split in {"train", "validation", "test"}
