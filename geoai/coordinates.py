from __future__ import annotations

import math

EARTH_RADIUS_KM = 6371.0088


def lat_lon_to_vector(lat: float, lon: float) -> tuple[float, float, float]:
    lat_radians, lon_radians = math.radians(lat), math.radians(lon)
    return (
        math.cos(lat_radians) * math.cos(lon_radians),
        math.cos(lat_radians) * math.sin(lon_radians),
        math.sin(lat_radians),
    )


def vector_to_lat_lon(x: float, y: float, z: float) -> tuple[float, float]:
    length = math.sqrt(x * x + y * y + z * z)
    if length == 0:
        raise ValueError("coordinate vector cannot be zero")
    x, y, z = x / length, y / length, z / length
    lat = math.degrees(math.atan2(z, math.sqrt(x * x + y * y)))
    lon = math.degrees(math.atan2(y, x))
    return lat, lon


def haversine_km(first_lat: float, first_lon: float, second_lat: float, second_lon: float) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (first_lat, first_lon, second_lat, second_lon))
    a = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))
