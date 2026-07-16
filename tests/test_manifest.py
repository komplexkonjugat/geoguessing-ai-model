from types import SimpleNamespace

import geoai.mapillary as mapillary
from geoai.manifest import ImageRecord, assign_spatial_split, grid_cell
from google.protobuf.message import DecodeError
import mercantile
import pytest
import requests

from geoai.mapillary import (
    MapillaryAuthenticationError,
    MapillaryRequestError,
    MapillaryTransportError,
    _discover_images_graph,
    _record,
    _request,
    _request_vector_tile,
    _tile_feature_record,
    hydrate_images,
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


def test_mapillary_login_redirect_is_reported_as_authentication_failure(monkeypatch):
    session = requests.Session()
    monkeypatch.setattr(
        session,
        "get",
        lambda *args, **kwargs: SimpleNamespace(status_code=302),
    )

    with pytest.raises(MapillaryAuthenticationError, match="redirected to login") as error:
        _request(
            session,
            "https://example.test/tile",
            "secret-token",
            60,
            params={"access_token": "secret-token"},
            request_name="vector-tile discovery",
        )
    assert "secret-token" not in str(error.value)


def test_malformed_vector_tile_response_is_retried(monkeypatch):
    responses = iter((b"invalid-one", b"invalid-two", b"valid"))
    attempts = []
    delays = []

    def request(*args, **kwargs):
        attempts.append(1)
        return SimpleNamespace(content=next(responses))

    def decode(content, *args, **kwargs):
        if content != b"valid":
            raise DecodeError("invalid tile")
        return {"features": []}

    monkeypatch.setattr(mapillary, "_request", request)
    monkeypatch.setattr(mapillary, "vt_bytes_to_geojson", decode)
    monkeypatch.setattr(mapillary.time, "sleep", delays.append)

    result = _request_vector_tile(
        requests.Session(),
        "https://example.test/tile",
        "token",
        60,
        mercantile.Tile(1, 2, 14),
    )

    assert result == {"features": []}
    assert len(attempts) == 3
    assert delays == [1, 2]


def test_vector_tile_login_redirect_uses_cooldown_before_retry(monkeypatch):
    attempts = []
    delays = []

    def request(*args, **kwargs):
        attempts.append(1)
        if len(attempts) < 3:
            raise MapillaryAuthenticationError("redirected")
        return SimpleNamespace(content=b"valid")

    monkeypatch.setattr(mapillary, "_request", request)
    monkeypatch.setattr(
        mapillary, "vt_bytes_to_geojson", lambda *args, **kwargs: {"features": []}
    )
    monkeypatch.setattr(mapillary.time, "sleep", delays.append)

    result = _request_vector_tile(
        requests.Session(),
        "https://example.test/tile",
        "token",
        60,
        mercantile.Tile(1, 2, 14),
    )

    assert result == {"features": []}
    assert len(attempts) == 3
    assert delays == [30, 60]


def test_persistently_malformed_vector_tile_is_skipped_after_bounded_retries(monkeypatch):
    attempts = []
    monkeypatch.setattr(
        mapillary,
        "_request",
        lambda *args, **kwargs: (attempts.append(1), SimpleNamespace(content=b"invalid"))[1],
    )
    monkeypatch.setattr(
        mapillary,
        "vt_bytes_to_geojson",
        lambda *args, **kwargs: (_ for _ in ()).throw(DecodeError("invalid tile")),
    )
    monkeypatch.setattr(mapillary.time, "sleep", lambda _: None)

    with pytest.raises(MapillaryTransportError, match="invalid data after 4 attempts"):
        _request_vector_tile(
            requests.Session(),
            "https://example.test/tile",
            "token",
            60,
            mercantile.Tile(1, 2, 14),
        )
    assert len(attempts) == 4


def test_graph_discovery_fallback_returns_hydrated_candidates(monkeypatch):
    payloads = iter(
        (
            {
                "data": [
                    {
                        "id": "first",
                        "geometry": {"coordinates": [18.0, 59.0]},
                        "thumb_1024_url": "https://example.test/first.jpg",
                    }
                ],
                "paging": {"cursors": {"after": "next"}},
            },
            {
                "data": [
                    {
                        "id": "second",
                        "geometry": {"coordinates": [18.01, 59.01]},
                        "thumb_1024_url": "https://example.test/second.jpg",
                    }
                ]
            },
        )
    )
    requests_seen = []

    def request(*args, **kwargs):
        requests_seen.append(kwargs["params"])
        payload = next(payloads)
        return SimpleNamespace(json=lambda: payload)

    monkeypatch.setattr(mapillary, "tile_bboxes", lambda *args: ["17,58,19,60"])
    monkeypatch.setattr(mapillary, "_request", request)
    monkeypatch.setattr(mapillary.time, "sleep", lambda _: None)

    records = _discover_images_graph(
        requests.Session(), "token", "17,58,19,60", 2, 60
    )

    assert {record.image_id for record in records} == {"first", "second"}
    assert all(record.image_url for record in records)
    assert requests_seen[1]["after"] == "next"


def test_hydration_reuses_metadata_returned_by_graph_discovery(monkeypatch):
    record = ImageRecord(
        "id", "mapillary", "https://example.test/image.jpg", 59.0, 18.0
    )
    monkeypatch.setattr(
        mapillary,
        "_request",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("unexpected request")),
    )

    assert list(hydrate_images("token", [record], pause_seconds=0)) == [record]
