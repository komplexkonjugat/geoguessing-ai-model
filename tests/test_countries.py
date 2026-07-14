from geoai.countries import CountryIndex


def test_country_index_handles_polygon_and_hole():
    index = CountryIndex(
        [{"properties": {"ISO_A2": "AA"}, "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]], [[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]]}}],
        "ISO_A2",
    )
    assert index.lookup(0.5, 0.5) == "AA"
    assert index.lookup(2, 2) is None
    assert index.lookup(5, 5) is None

