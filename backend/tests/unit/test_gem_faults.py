from shapely.geometry import LineString

from app.ingestion.gem_faults import _intersects_bbox

CORRIDOR_BBOX = (72.9, 34.7, 73.3, 35.3)


def test_intersects_bbox_true_for_line_crossing_corridor():
    line = LineString([(72.8, 35.0), (73.1, 35.1)])
    assert _intersects_bbox(line, CORRIDOR_BBOX) is True


def test_intersects_bbox_true_for_line_fully_inside():
    line = LineString([(73.0, 35.0), (73.05, 35.05)])
    assert _intersects_bbox(line, CORRIDOR_BBOX) is True


def test_intersects_bbox_false_for_line_far_away():
    line = LineString([(74.5, 36.5), (74.6, 36.6)])
    assert _intersects_bbox(line, CORRIDOR_BBOX) is False


def test_intersects_bbox_false_just_outside_edge():
    line = LineString([(73.4, 35.5), (73.5, 35.6)])
    assert _intersects_bbox(line, CORRIDOR_BBOX) is False
