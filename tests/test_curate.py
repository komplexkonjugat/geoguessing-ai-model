from pathlib import Path

from PIL import Image

from geoai.curate import curate
from geoai.manifest import ImageRecord


def test_curate_removes_nearby_frames_from_same_sequence(tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    Image.new("RGB", (32, 32), "red").save(image_path)
    rows = [
        ImageRecord("1", "test", "", 59.0, 18.0, sequence_id="s", country="SE", local_path=str(image_path)),
        ImageRecord("2", "test", "", 59.0001, 18.0, sequence_id="s", country="SE", local_path=str(image_path)),
    ]
    assert len(curate(rows, min_distance_metres=75, max_per_country=10)) == 1

