from geoai.manifest import ImageRecord, assign_spatial_split, grid_cell
import pytest

from geoai.mapillary import (
    MapillaryRequestError,
    _record,
    _tile_feature_record,
    iter_images,
    redact_access_token,
    tile_bboxes,
)


def test_same_grid_cell_is_always_same_split():
    first = ImageRecord("1", "test", "", 59.300, 18.000, country="SE")
    second = ImageRecord("2", "test", "", 59.301, 18.001, country="SE")
    assert grid_cell(first.lat, first.lon, 0.25) == grid_cell(second.lat, second.lon, 0.25)
    assert assign_spatial_split(first) == assign_spatial_split(second)


def test_mapillary_urls_are_redacted_before_requests_or_errors():
    url = "https://graph.mapillary.com/images?access_token=secret&after=cursor"
    assert redact_access_token(url) == "https://graph.mapillary.com/images?after=cursor"


def test_large_bbox_is_split_to_conservative_mapillary_area_limit():
    for bbox in tile_bboxes("17.6,59.1,18.3,59.5"):
        min_lon, min_lat, max_lon, max_lat = map(float, bbox.split(","))
        assert (max_lon - min_lon) * (max_lat - min_lat) <= 0.001001


def test_zero_max_images_requires_no_network_request():
    assert list(iter_images("token", "17.6,59.1,17.7,59.2", 0)) == []


def test_mapillary_record_accepts_string_sequence_metadata():
    record = _record(
        {
            "id": "image-id",
            "geometry": {"coordinates": [18.0, 59.0]},
            "thumb_1024_url": "https://example.test/image.jpg",
            "sequence": "sequence-id",
            "creator": "contributor",
        }
    )
    assert record is not None
    assert record.sequence_id == "sequence-id"
    assert record.author == "contributor"


def test_vector_tile_image_feature_becomes_metadata_candidate():
    record = _tile_feature_record(
        {
            "properties": {"id": 123, "sequence_id": "sequence", "captured_at": 42},
            "geometry": {"type": "Point", "coordinates": [18.0, 59.0]},
        },
        (17.9, 58.9, 18.1, 59.1),
    )
    assert record is not None
    assert record.image_id == "123"
    assert record.sequence_id == "sequence"


def test_manifest_round_trips_optional_region_label():
    record = ImageRecord("id", "source", "", 59.0, 18.0, country="SE", region="stockholm")
    assert ImageRecord.from_dict({"image_id": "id", "source": "source", "image_url": "", "lat": 59.0, "lon": 18.0, "country": "SE", "region": "stockholm"}).region == record.region


def test_mapillary_request_error_retains_status_for_nonfatal_callers():
    error = MapillaryRequestError("tile", 404, "not found")
    assert error.status_code == 404
