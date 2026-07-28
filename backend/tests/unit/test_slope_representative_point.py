"""Prototype (option 1): slope-representative soil-sampling point.

A corridor segment's centroid sits on the road/valley floor, so SoilGrids there
returns alluvial fines. `slope_representative_point` offsets the sample onto the
adjacent slope (the real failure surface), toward the flank away from the river.
"""

import math
from types import SimpleNamespace

from geoalchemy2.shape import from_shape
from pyproj import Transformer
from shapely.geometry import LineString, box

from app.core.geo import aoi_representative_point, slope_representative_point

# A ~2km-long, ~2.4km-wide (±1200m) corridor segment near the real corridor's
# latitude, built in the corridor's projected CRS then reprojected to WGS84 so
# the polygon looks like a real segment buffer.
_CRS = "EPSG:32643"
_TO_WGS = Transformer.from_crs(_CRS, "EPSG:4326", always_xy=True)
_TO_PROJ = Transformer.from_crs("EPSG:4326", _CRS, always_xy=True)

# Center the synthetic segment at a real-ish corridor point (~34.9N, 73.1E).
_CX, _CY = _TO_PROJ.transform(73.10, 34.90)
# Axis runs east-west (2km long), buffer ±1200m north-south.
_SEG_PROJ = box(_CX - 1000, _CY - 1200, _CX + 1000, _CY + 1200)


def _seg_wgs84():
    from shapely.ops import transform as shapely_transform

    return shapely_transform(lambda x, y, z=None: _TO_WGS.transform(x, y), _SEG_PROJ)


def _make_aoi(boundary_wgs84):
    return SimpleNamespace(
        code="thakot_dasu_kkh_seg_042",
        boundary=from_shape(boundary_wgs84, srid=4326),
        centroid=from_shape(boundary_wgs84.centroid, srid=4326),
        config_snapshot={"crs_projected": _CRS},
    )


def _dist_m(p1, p2):
    x1, y1 = _TO_PROJ.transform(p1[1], p1[0])
    x2, y2 = _TO_PROJ.transform(p2[1], p2[0])
    return math.hypot(x2 - x1, y2 - y1)


def test_offsets_off_the_centroid_by_the_requested_distance():
    aoi = _make_aoi(_seg_wgs84())
    centroid = aoi_representative_point(aoi)
    slope = slope_representative_point(aoi, offset_m=1500.0)
    # Moved ~1500m off the valley-floor centroid -- deliberately past the
    # segment's own buffer, onto the slope.
    assert 1400.0 < _dist_m(centroid, slope) < 1600.0


def test_default_offset_leaves_the_segment_footprint():
    # The 1.5km default must land OUTSIDE the 2.4km-wide segment buffer -- the
    # whole point is to clear the valley floor, not stay in-segment.
    from shapely.geometry import Point

    seg = _seg_wgs84()
    aoi = _make_aoi(seg)
    lat, lon = slope_representative_point(aoi, side="left")
    assert not seg.contains(Point(lon, lat))


def test_river_geometry_selects_the_far_flank():
    seg = _seg_wgs84()
    aoi = _make_aoi(seg)
    # River hugging the SOUTHERN edge of the segment (like the Indus on one bank).
    south_edge_proj = LineString([(_CX - 1000, _CY - 1150), (_CX + 1000, _CY - 1150)])
    from shapely.ops import transform as shapely_transform

    river = shapely_transform(lambda x, y, z=None: _TO_WGS.transform(x, y), south_edge_proj)

    lat, lon = slope_representative_point(aoi, offset_m=1500.0, river_wgs84=river)
    centroid_lat, centroid_lon = aoi_representative_point(aoi)
    # Sample must land on the NORTH (far-from-river) flank.
    assert lat > centroid_lat


def test_river_fan_avoids_a_downstream_meander():
    # Straight river along the south edge, then a meander sweeping NORTH on the
    # east side. A naive straight-north push from the centroid would head toward
    # that meander; the fan search must veer to keep clear of the whole line.
    from shapely.ops import transform as shapely_transform

    river_proj = LineString(
        [(_CX - 1000, _CY - 1100), (_CX + 600, _CY - 1100), (_CX + 1400, _CY + 1600)]
    )
    river = shapely_transform(lambda x, y, z=None: _TO_WGS.transform(x, y), river_proj)
    aoi = _make_aoi(_seg_wgs84())
    lat, lon = slope_representative_point(aoi, offset_m=1500.0, river_wgs84=river)
    # Chosen point should be comfortably clear of the river (well beyond the
    # ~1.1km centroid-to-river baseline), i.e. the fan actually helped.
    x, y = _TO_PROJ.transform(lon, lat)
    from shapely.geometry import Point

    assert river_proj.distance(Point(x, y)) > 1300.0


def test_falls_back_to_centroid_without_projected_crs():
    seg = _seg_wgs84()
    aoi = _make_aoi(seg)
    aoi.config_snapshot = {}  # no crs_projected
    assert slope_representative_point(aoi) == aoi_representative_point(aoi)
