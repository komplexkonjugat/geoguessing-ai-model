from geoai.coordinates import haversine_km, lat_lon_to_vector, vector_to_lat_lon


def test_coordinate_vector_round_trip():
    lat, lon = vector_to_lat_lon(*lat_lon_to_vector(59.3293, 18.0686))
    assert abs(lat - 59.3293) < 1e-6
    assert abs(lon - 18.0686) < 1e-6


def test_haversine_zero_for_same_coordinate():
    assert haversine_km(59.0, 18.0, 59.0, 18.0) == 0
