import pytest
import respx
from httpx import Response
from shapely.geometry import LineString, Point

from app.core.corridor_loader import (
    CorridorGeometryError,
    NOMINATIM_URL,
    _RoadGraph,
    _build_road_graph,
    _geocode_place,
    _node_key,
    _way_length_m,
    segment_corridor,
)


def test_node_key_rounds_to_a_stable_precision():
    assert _node_key(72.92861001, 34.78635629) == _node_key(72.9286100, 34.7863563)


def test_way_length_m_matches_geodesic_distance_for_a_short_hop():
    # Roughly 1 degree of longitude at the equator is ~111.2km; over a tiny
    # span the geodesic distance should be close to the simple flat estimate.
    coords = [(0.0, 0.0), (0.01, 0.0)]
    length_m = _way_length_m(coords)
    assert 1100 < length_m < 1120


class TestRoadGraph:
    def test_shortest_path_through_a_simple_chain(self):
        graph = _RoadGraph()
        graph.add_way([(0.0, 0.0), (0.01, 0.0)])
        graph.add_way([(0.01, 0.0), (0.02, 0.0)])
        start_key = _node_key(0.0, 0.0)
        end_key = _node_key(0.02, 0.0)
        coords = graph.shortest_path_coords(start_key, end_key)
        assert coords[0] == pytest.approx((0.0, 0.0))
        assert coords[-1] == pytest.approx((0.02, 0.0))

    def test_shortest_path_prefers_the_shorter_of_two_routes(self):
        graph = _RoadGraph()
        # Direct short route.
        graph.add_way([(0.0, 0.0), (0.0, 1.0)])
        # Longer detour between the same two endpoints.
        graph.add_way([(0.0, 0.0), (1.0, 0.5), (0.0, 1.0)])
        start_key = _node_key(0.0, 0.0)
        end_key = _node_key(0.0, 1.0)
        coords = graph.shortest_path_coords(start_key, end_key)
        # The direct route is just the two endpoints -- the detour would add
        # a third point near (1.0, 0.5).
        assert len(coords) == 2

    def test_shortest_path_handles_a_loop_near_the_route(self):
        # Mirrors the real Thakot-area topology found live: a small loop
        # branches off the main chain but the main route still connects start
        # to end directly.
        graph = _RoadGraph()
        graph.add_way([(0.0, 0.0), (0.01, 0.0)])
        graph.add_way([(0.01, 0.0), (0.02, 0.0)])
        # A loop hanging off the midpoint that returns to itself.
        graph.add_way([(0.01, 0.0), (0.015, 0.005), (0.015, -0.005), (0.01, 0.0)])
        start_key = _node_key(0.0, 0.0)
        end_key = _node_key(0.02, 0.0)
        coords = graph.shortest_path_coords(start_key, end_key)
        assert coords[0] == pytest.approx((0.0, 0.0))
        assert coords[-1] == pytest.approx((0.02, 0.0))

    def test_shortest_path_raises_when_disconnected(self):
        graph = _RoadGraph()
        graph.add_way([(0.0, 0.0), (0.01, 0.0)])
        graph.add_way([(5.0, 5.0), (5.01, 5.0)])  # unrelated, disconnected component
        start_key = _node_key(0.0, 0.0)
        end_key = _node_key(5.01, 5.0)
        with pytest.raises(CorridorGeometryError):
            graph.shortest_path_coords(start_key, end_key)

    def test_nearest_node_finds_closest_by_real_distance(self):
        graph = _RoadGraph()
        graph.add_way([(0.0, 0.0), (0.0, 1.0)])
        graph.add_way([(10.0, 10.0), (10.0, 11.0)])
        key, dist_km = graph.nearest_node(Point(0.001, 0.001))
        assert key == _node_key(0.0, 0.0)
        assert dist_km < 1.0


def test_build_road_graph_raises_when_no_ways():
    with pytest.raises(CorridorGeometryError):
        _build_road_graph([{"type": "node", "id": 1, "lat": 0.0, "lon": 0.0}])


def test_segment_corridor_produces_expected_chainage_and_handles_uneven_length():
    # ~8.875km line at this latitude (verified against a real projected CRS),
    # segmented into 1km chunks -> 8 full segments + 1 short final segment.
    line = LineString([(73.20, 35.25), (73.20, 35.33)])
    segments, total_km = segment_corridor(line, "EPSG:32643", segment_length_km=1.0, buffer_m=750)

    assert 8.8 < total_km < 8.95
    assert len(segments) == 9
    assert segments[0].chainage_start_km == 0.0
    assert segments[0].chainage_end_km == 1.0
    assert segments[-1].chainage_end_km == pytest.approx(total_km)
    # Every segment's chunk should be shorter than the last for the final one.
    assert segments[-1].chainage_end_km - segments[-1].chainage_start_km < 1.0
    for s in segments:
        assert s.boundary_wgs84.is_valid
        assert s.boundary_wgs84.area > 0
        assert s.centerline_wgs84.length > 0


@pytest.mark.asyncio
@respx.mock
async def test_geocode_place_prefers_settlement_over_infrastructure_match():
    respx.get(NOMINATIM_URL).mock(
        return_value=Response(
            200,
            json=[
                {"lat": "35.32", "lon": "73.19", "display_name": "Dasu Dam", "type": "dam", "osm_type": "node", "osm_id": 1},
                {"lat": "35.2686424", "lon": "73.2240114", "display_name": "Dasu town", "type": "town", "osm_type": "node", "osm_id": 2},
            ],
        )
    )
    result = await _geocode_place("Dasu, Kohistan Upper", country="Pakistan")
    assert result["osm_id"] == 2
    assert result["lat"] == pytest.approx(35.2686424)


@pytest.mark.asyncio
@respx.mock
async def test_geocode_place_raises_when_no_results():
    respx.get(NOMINATIM_URL).mock(return_value=Response(200, json=[]))
    with pytest.raises(CorridorGeometryError):
        await _geocode_place("Nowhere Real", country="Pakistan")
