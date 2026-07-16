from pathlib import Path

from PIL import Image

from geoai.manifest import ImageRecord, read_jsonl, write_jsonl
from geoai.snapshot_nordic import create_snapshot


def test_snapshot_only_includes_complete_configured_regions(tmp_path: Path):
    regions_dir = tmp_path / "regions"
    image_paths = []
    for index in range(3):
        path = tmp_path / f"image-{index}.jpg"
        Image.new("RGB", (8, 8), (index * 60, 20, 40)).save(path)
        image_paths.append(path)

    stockholm = regions_dir / "stockholm" / "downloaded.jsonl"
    write_jsonl(
        stockholm,
        [
            ImageRecord(
                f"se-{index}",
                "mapillary",
                "",
                59.3 + index * 0.1,
                18.0,
                country="SE",
                region="stockholm",
                local_path=str(image_paths[index]),
                perceptual_hash=("0" if index == 0 else "1") * 64,
            )
            for index in range(2)
        ],
    )
    incomplete = regions_dir / "oslo" / "downloaded.jsonl"
    write_jsonl(
        incomplete,
        [
            ImageRecord(
                "no-1",
                "mapillary",
                "",
                59.9,
                10.7,
                country="NO",
                region="oslo",
                local_path=str(tmp_path / "missing.jpg"),
                perceptual_hash="1" * 64,
            )
        ],
    )
    regions_file = tmp_path / "regions.tsv"
    regions_file.write_text("stockholm\tSE\t0,0,1,1\noslo\tNO\t0,0,1,1\n", encoding="utf-8")

    output = tmp_path / "snapshot"
    metadata = create_snapshot(
        regions_dir,
        regions_file,
        output,
        min_distance_metres=0,
        max_per_country=10,
        cell_degrees=0.05,
    )
    rows = list(read_jsonl(output / "spatial.jsonl"))
    assert metadata["source_regions"] == ["stockholm"]
    assert metadata["downloaded_rows"] == 2
    assert metadata["manifest"] == "spatial.jsonl"
    assert len(rows) == 2
    assert all(row.split in {"train", "validation", "test"} for row in rows)
