from __future__ import annotations

import hashlib
import time
from dataclasses import replace
from math import ceil, sqrt
from typing import Iterator
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import mercantile
import requests
from google.protobuf.message import DecodeError
from vt2geojson.tools import vt_bytes_to_geojson

from .manifest import ImageRecord

GRAPH_URL = "https://graph.mapillary.com"
VECTOR_TILE_URL = "https://tiles.mapillary.com/maps/vtp/mly1_public/2/{z}/{x}/{y}/"
FIELDS = "id,geometry,computed_geometry,sequence,captured_at,creator,thumb_1024_url"
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
# Mapillary documents a 0.010 square-degree maximum, but dense urban imagery can
# still overload the backend well below that. Keep individual searches small.
MAX_BBOX_AREA = 0.001
DEFAULT_TIMEOUT_SECONDS = 60
IMAGE_TILE_ZOOM = 14
TILE_REDIRECT_RETRY_SECONDS = (30, 60, 120)
GRAPH_DISCOVERY_MAX_BBOX_AREA = 0.0001
GRAPH_DISCOVERY_LIMIT = 100
GRAPH_DISCOVERY_PAUSE_SECONDS = 0.25


class MapillaryRequestError(RuntimeError):
    def __init__(self, request_name: str, status_code: int, body: str) -> None:
        super().__init__(f"Mapillary {request_name} failed with HTTP {status_code}: {body}")
        self.status_code = status_code
        self.body = body


class MapillaryTransportError(RuntimeError):
    """A network failure after all bounded retry attempts."""


class MapillaryAuthenticationError(RuntimeError):
    """The API redirected an authenticated request to an interactive login."""


def parse_bbox(value: str) -> tuple[float, float, float, float]:
    values = tuple(float(item) for item in value.split(","))
    if len(values) != 4:
        raise ValueError("bbox must be min_lon,min_lat,max_lon,max_lat")
    min_lon, min_lat, max_lon, max_lat = values
    if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
        raise ValueError("bbox is outside valid longitude/latitude bounds")
    return values


def tile_bboxes(value: str, max_area: float = MAX_BBOX_AREA) -> list[str]:
    """Split a requested area into Mapillary-safe bounding boxes.

    Mapillary caps each image-search request at 0.010 square degrees. Dense
    city coverage can fail below that limit, so use a deliberately smaller tile.
    """
    min_lon, min_lat, max_lon, max_lat = parse_bbox(value)
    if max_area <= 0:
        raise ValueError("max_area must be positive")
    maximum_side = sqrt(max_area)
    columns = max(1, ceil((max_lon - min_lon) / maximum_side))
    rows = max(1, ceil((max_lat - min_lat) / maximum_side))
    lon_step = (max_lon - min_lon) / columns
    lat_step = (max_lat - min_lat) / rows
    return [
        f"{min_lon + column * lon_step:.8f},{min_lat + row * lat_step:.8f},"
        f"{min_lon + (column + 1) * lon_step:.8f},{min_lat + (row + 1) * lat_step:.8f}"
        for row in range(rows)
        for column in range(columns)
    ]


def _record(item: dict) -> ImageRecord | None:
    geometry = item.get("computed_geometry") or item.get("geometry") or {}
    coordinates = geometry.get("coordinates")
    if not isinstance(coordinates, list) or len(coordinates) < 2 or not item.get("thumb_1024_url"):
        return None
    creator = item.get("creator")
    sequence = item.get("sequence")
    creator_name = (
        str(creator.get("username")) if isinstance(creator, dict) and creator.get("username")
        else str(creator) if isinstance(creator, str) and creator
        else None
    )
    sequence_id = (
        str(sequence.get("id")) if isinstance(sequence, dict) and sequence.get("id")
        else str(sequence) if isinstance(sequence, str) and sequence
        else None
    )
    return ImageRecord(
        image_id=str(item["id"]),
        source="mapillary",
        image_url=item["thumb_1024_url"],
        lon=float(coordinates[0]),
        lat=float(coordinates[1]),
        sequence_id=sequence_id,
        captured_at=item.get("captured_at"),
        author=creator_name,
        license="CC-BY-SA-4.0",
    )


def redact_access_token(url: str) -> str:
    """Remove API credentials from a URL before following or reporting it."""
    parsed = urlsplit(url)
    query = [(key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True) if key != "access_token"]
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path, urlencode(query), parsed.fragment))


def _tile_feature_record(feature: dict, bbox: tuple[float, float, float, float]) -> ImageRecord | None:
    """Convert Mapillary's vector-tile image feature into a metadata candidate."""
    properties = feature.get("properties") or {}
    geometry = feature.get("geometry") or {}
    coordinates = geometry.get("coordinates")
    image_id = properties.get("id") or feature.get("id")
    if not image_id or not isinstance(coordinates, list) or len(coordinates) < 2:
        return None
    lon, lat = float(coordinates[0]), float(coordinates[1])
    min_lon, min_lat, max_lon, max_lat = bbox
    if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
        return None
    captured_at = properties.get("captured_at")
    return ImageRecord(
        image_id=str(image_id),
        source="mapillary",
        image_url="",  # Filled by the small per-image Graph metadata request.
        lon=lon,
        lat=lat,
        sequence_id=str(properties["sequence_id"]) if properties.get("sequence_id") else None,
        captured_at=int(captured_at) if captured_at is not None else None,
        license="CC-BY-SA-4.0",
    )


def _request(
    session: requests.Session,
    url: str,
    token: str,
    timeout_seconds: float,
    *,
    params: dict | None = None,
    request_name: str,
) -> requests.Response:
    """Perform a bounded request without ever including credentials in errors."""
    response = None
    last_error: requests.RequestException | None = None
    for attempt in range(4):
        try:
            response = session.get(
                redact_access_token(url),
                params=params,
                timeout=timeout_seconds,
                allow_redirects=False,
            )
        except (requests.Timeout, requests.ConnectionError) as error:
            last_error = error
            if attempt < 3:
                time.sleep(2**attempt)
            continue
        if 300 <= response.status_code < 400:
            raise MapillaryAuthenticationError(
                f"Mapillary {request_name} redirected to login; the access token is not accepted "
                "by this endpoint."
            )
        if response.status_code not in RETRYABLE_STATUS_CODES:
            break
        if attempt < 3:
            retry_after = response.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 2**attempt
            time.sleep(delay)
    if response is None:
        raise MapillaryTransportError(
            f"Mapillary {request_name} timed out or could not connect after 4 attempts."
        ) from last_error
    if not response.ok:
        body = response.text[:500].replace(token, "[REDACTED]")
        raise MapillaryRequestError(request_name, response.status_code, body)
    return response


def _request_vector_tile(
    session: requests.Session,
    url: str,
    token: str,
    timeout_seconds: float,
    tile: mercantile.Tile,
) -> dict:
    """Fetch and decode a tile, retrying successful responses with invalid protobuf bodies."""
    last_error = None
    for attempt in range(4):
        try:
            response = _request(
                session,
                url,
                token,
                timeout_seconds,
                params={"access_token": token},
                request_name="vector-tile discovery",
            )
        except MapillaryAuthenticationError as error:
            last_error = error
            if attempt < 3:
                time.sleep(TILE_REDIRECT_RETRY_SECONDS[attempt])
            continue
        try:
            return vt_bytes_to_geojson(
                response.content, tile.x, tile.y, tile.z, layer="image"
            )
        except DecodeError as error:
            last_error = error
            if attempt < 3:
                time.sleep(2**attempt)
    if isinstance(last_error, MapillaryAuthenticationError):
        raise MapillaryAuthenticationError(
            f"Mapillary vector tile {tile.x}/{tile.y}/{tile.z} repeatedly redirected to login "
            "after cooldown retries; tile access is unavailable."
        ) from last_error
    raise MapillaryTransportError(
        f"Mapillary vector tile {tile.x}/{tile.y}/{tile.z} returned invalid data after 4 attempts."
    ) from last_error


def _discover_images_graph(
    session: requests.Session,
    token: str,
    bbox: str,
    max_images: int,
    timeout_seconds: float,
) -> list[ImageRecord]:
    """Discover images through bounded Graph searches when vector tiles are unavailable."""
    cells = tile_bboxes(bbox, GRAPH_DISCOVERY_MAX_BBOX_AREA)
    print(f"falling back to Mapillary Graph discovery across {len(cells)} bounding boxes")
    candidates: dict[str, ImageRecord] = {}
    skipped_cells = 0
    for cell_number, cell in enumerate(cells, start=1):
        after = None
        while True:
            params = {
                "access_token": token,
                "bbox": cell,
                "limit": GRAPH_DISCOVERY_LIMIT,
                "fields": FIELDS,
            }
            if after:
                params["after"] = after
            try:
                response = _request(
                    session,
                    f"{GRAPH_URL}/images",
                    token,
                    timeout_seconds,
                    params=params,
                    request_name="Graph image discovery",
                )
            except (MapillaryRequestError, MapillaryTransportError) as error:
                skipped_cells += 1
                if skipped_cells <= 3:
                    print(f"skipping unavailable Graph discovery cell {cell}: {error}")
                break
            payload = response.json()
            for item in payload.get("data", []):
                record = _record(item)
                if record:
                    candidates.setdefault(record.image_id, record)
            cursors = (payload.get("paging") or {}).get("cursors") or {}
            after = cursors.get("after")
            if not after:
                break
            time.sleep(GRAPH_DISCOVERY_PAUSE_SECONDS)
        if cell_number % 250 == 0 or cell_number == len(cells):
            print(
                f"searched {cell_number}/{len(cells)} Graph discovery cells; "
                f"found {len(candidates)} unique images"
            )
        if cell_number < len(cells):
            time.sleep(GRAPH_DISCOVERY_PAUSE_SECONDS)

    selected = sorted(
        candidates.values(),
        key=lambda record: hashlib.sha256(record.image_id.encode("utf-8")).digest(),
    )[:max_images]
    if skipped_cells:
        print(f"skipped {skipped_cells} unavailable Graph discovery cells")
    return selected


def discover_images(
    token: str,
    bbox: str,
    max_images: int,
    pause_seconds: float = 0.25,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> list[ImageRecord]:
    """Discover a bounded, deterministic set of image candidates via vector tiles."""
    bounds = parse_bbox(bbox)
    if max_images <= 0:
        return []
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    session = requests.Session()
    session.headers["Authorization"] = f"OAuth {token}"
    min_lon, min_lat, max_lon, max_lat = bounds
    tiles = list(mercantile.tiles(min_lon, min_lat, max_lon, max_lat, zooms=IMAGE_TILE_ZOOM))
    print(f"discovering Mapillary candidates from {len(tiles)} vector tiles")
    candidates: dict[str, ImageRecord] = {}
    skipped_tiles = 0
    for number, tile in enumerate(tiles, start=1):
        url = VECTOR_TILE_URL.format(z=tile.z, x=tile.x, y=tile.y)
        try:
            geojson = _request_vector_tile(
                session,
                url,
                token,
                timeout_seconds,
                tile,
            )
        except MapillaryAuthenticationError as error:
            print(f"vector-tile discovery unavailable: {error}")
            return _discover_images_graph(
                session, token, bbox, max_images, timeout_seconds
            )
        except (MapillaryRequestError, MapillaryTransportError) as error:
            skipped_tiles += 1
            if skipped_tiles <= 3:
                print(f"skipping unavailable vector tile {tile.x}/{tile.y}: {error}")
            continue
        for feature in geojson.get("features", []):
            candidate = _tile_feature_record(feature, bounds)
            if candidate:
                candidates.setdefault(candidate.image_id, candidate)
        if number < len(tiles):
            time.sleep(pause_seconds)

    selected = sorted(
        candidates.values(),
        key=lambda record: hashlib.sha256(record.image_id.encode("utf-8")).digest(),
    )[:max_images]
    if skipped_tiles:
        print(f"skipped {skipped_tiles} unavailable vector tiles; continuing with discovered coverage")
    return selected


def hydrate_images(
    token: str,
    candidates: list[ImageRecord],
    pause_seconds: float = 0.25,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    completed_count: int = 0,
) -> Iterator[ImageRecord]:
    """Fetch thumbnail metadata for selected IDs, skipping deleted/unavailable images."""
    session = requests.Session()
    session.headers["Authorization"] = f"OAuth {token}"
    total = completed_count + len(candidates)
    for number, candidate in enumerate(candidates, start=1):
        if candidate.image_url:
            record = candidate
        else:
            try:
                response = _request(
                    session, f"{GRAPH_URL}/{candidate.image_id}", token, timeout_seconds,
                    params={"fields": FIELDS}, request_name="image metadata"
                )
            except MapillaryRequestError as error:
                if error.status_code in {400, 404}:
                    print(f"skipping unavailable Mapillary image {candidate.image_id}")
                    continue
                raise
            except MapillaryTransportError as error:
                print(f"skipping image {candidate.image_id} after network retries: {error}")
                continue
            record = _record(response.json())
        if record:
            yield record
        if number % 100 == 0 or number == len(candidates):
            print(f"hydrated {completed_count + number}/{total} selected image IDs")
        if number < len(candidates) and not candidate.image_url:
            time.sleep(pause_seconds)


def iter_images(
    token: str,
    bbox: str,
    max_images: int,
    pause_seconds: float = 0.25,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> Iterator[ImageRecord]:
    """Compatibility wrapper for one-shot discovery and metadata hydration."""
    yield from hydrate_images(token, discover_images(token, bbox, max_images, pause_seconds, timeout_seconds), pause_seconds, timeout_seconds)


def relabel(record: ImageRecord, country: str, region: str | None = None) -> ImageRecord:
    return replace(record, country=country, region=region or record.region)
