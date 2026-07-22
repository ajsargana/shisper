from shapely.geometry import LineString, Point, Polygon

from app.ingestion.osm_infrastructure import _geometry_from_element, classify_infrastructure


def test_classify_bridge():
    assert classify_infrastructure({"bridge": "yes", "highway": "trunk"}) == "bridge"


def test_classify_tunnel():
    assert classify_infrastructure({"tunnel": "yes", "highway": "trunk"}) == "tunnel"


def test_classify_hospital_by_amenity_or_building():
    assert classify_infrastructure({"amenity": "hospital"}) == "hospital"
    assert classify_infrastructure({"building": "hospital"}) == "hospital"


def test_classify_school_by_amenity_or_building():
    assert classify_infrastructure({"amenity": "school"}) == "school"
    assert classify_infrastructure({"building": "school"}) == "school"
    assert classify_infrastructure({"building": "college"}) == "school"


def test_classify_power_tower_and_transformer():
    assert classify_infrastructure({"power": "tower"}) == "power_tower"
    assert classify_infrastructure({"power": "transformer"}) == "power_tower"


def test_classify_power_line():
    assert classify_infrastructure({"power": "line"}) == "power_line"


def test_classify_settlement():
    assert classify_infrastructure({"place": "village", "name": "X"}) == "settlement"
    assert classify_infrastructure({"place": "hamlet"}) == "settlement"
    assert classify_infrastructure({"place": "town"}) == "settlement"


def test_classify_generic_building():
    assert classify_infrastructure({"building": "yes"}) == "building"
    assert classify_infrastructure({"building": "residential"}) == "building"


def test_classify_other_amenity_catchall():
    assert classify_infrastructure({"amenity": "bank"}) == "other_amenity"
    assert classify_infrastructure({"amenity": "place_of_worship"}) == "other_amenity"


def test_classify_priority_bridge_over_building():
    # A bridge way could plausibly also carry other tags; bridge/tunnel take priority.
    assert classify_infrastructure({"bridge": "yes", "building": "yes"}) == "bridge"


def test_classify_none_for_untagged():
    assert classify_infrastructure({"highway": "trunk"}) is None
    assert classify_infrastructure({}) is None


def test_geometry_from_node_element():
    el = {"type": "node", "lat": 35.0, "lon": 73.1}
    geom = _geometry_from_element(el)
    assert isinstance(geom, Point)
    assert geom.x == 73.1 and geom.y == 35.0


def test_geometry_from_open_way_is_linestring():
    el = {
        "type": "way",
        "geometry": [{"lat": 35.0, "lon": 73.0}, {"lat": 35.1, "lon": 73.1}, {"lat": 35.2, "lon": 73.2}],
    }
    geom = _geometry_from_element(el)
    assert isinstance(geom, LineString)


def test_geometry_from_closed_way_is_polygon():
    el = {
        "type": "way",
        "geometry": [
            {"lat": 35.0, "lon": 73.0}, {"lat": 35.0, "lon": 73.1},
            {"lat": 35.1, "lon": 73.1}, {"lat": 35.0, "lon": 73.0},
        ],
    }
    geom = _geometry_from_element(el)
    assert isinstance(geom, Polygon)


def test_geometry_from_way_missing_geometry_returns_none():
    assert _geometry_from_element({"type": "way"}) is None
    assert _geometry_from_element({"type": "way", "geometry": [{"lat": 1, "lon": 1}]}) is None
