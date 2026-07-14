from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def point_in_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    """Ray-casting test; coordinates are GeoJSON [longitude, latitude]."""
    inside = False
    if len(ring) < 3:
        return False
    previous = ring[-1]
    for current in ring:
        x1, y1 = previous[:2]
        x2, y2 = current[:2]
        crosses = (y1 > lat) != (y2 > lat)
        if crosses:
            x_at_lat = (x2 - x1) * (lat - y1) / (y2 - y1) + x1
            if lon < x_at_lat:
                inside = not inside
        previous = current
    return inside


def point_in_polygon(lon: float, lat: float, polygon: list[list[list[float]]]) -> bool:
    return bool(polygon) and point_in_ring(lon, lat, polygon[0]) and not any(
        point_in_ring(lon, lat, hole) for hole in polygon[1:]
    )


class CountryIndex:
    """Small dependency-free GeoJSON point-in-country index.

    The GeoJSON must contain ISO 3166 alpha-2 codes in the configured property.
    Natural Earth Admin 0 data is a suitable offline source.
    """

    def __init__(self, features: list[dict[str, Any]], country_property: str) -> None:
        self.features = features
        self.country_property = country_property

    @classmethod
    def from_geojson(cls, path: Path, country_property: str = "ISO_A2") -> "CountryIndex":
        data = json.loads(path.read_text(encoding="utf-8"))
        features = data.get("features", [])
        if not isinstance(features, list):
            raise ValueError("Country boundary file must be a GeoJSON FeatureCollection")
        missing = [f for f in features if not f.get("properties", {}).get(country_property)]
        if missing:
            raise ValueError(f"Some country features lack {country_property}")
        return cls(features, country_property)

    def lookup(self, lon: float, lat: float) -> str | None:
        for feature in self.features:
            geometry = feature.get("geometry") or {}
            kind = geometry.get("type")
            coordinates = geometry.get("coordinates")
            if kind == "Polygon" and point_in_polygon(lon, lat, coordinates):
                return feature["properties"][self.country_property]
            if kind == "MultiPolygon" and any(
                point_in_polygon(lon, lat, polygon) for polygon in coordinates
            ):
                return feature["properties"][self.country_property]
        return None

