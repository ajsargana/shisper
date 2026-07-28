"""CRS reprojection helpers. Rasters are stored in their native CRS (typically
EPSG:4326 for downloaded DEM/satellite products); slope, area, and hydrology
math need equal-area, equal-distance pixels, so plugins reproject into the
AOI's local projected CRS (e.g. EPSG:32643 for Badsawat Lake) before computing."""

import math

import numpy as np
import rasterio
from geoalchemy2.shape import to_shape
from pyproj import Transformer
from rasterio.warp import Resampling, calculate_default_transform, reproject
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry
from shapely.ops import nearest_points
from shapely.ops import transform as shapely_transform


def reproject_array(
    src_array: np.ndarray,
    src_transform,
    src_crs,
    dst_crs: str,
    resampling: Resampling = Resampling.bilinear,
) -> tuple[np.ndarray, object, float]:
    """Reprojects a single-band array into `dst_crs`, returning
    (reprojected_array, dst_transform, approx_square_cell_size_m)."""
    height, width = src_array.shape
    dst_transform, dst_width, dst_height = calculate_default_transform(
        src_crs, dst_crs, width, height, *rasterio.transform.array_bounds(height, width, src_transform)
    )
    dst_array = np.zeros((dst_height, dst_width), dtype=src_array.dtype)
    reproject(
        source=src_array,
        destination=dst_array,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        resampling=resampling,
    )
    cell_size_m = abs(dst_transform.a)
    return dst_array, dst_transform, cell_size_m


def reproject_dem_file(file_path: str, dst_crs: str) -> tuple[np.ndarray, object, str, float]:
    with rasterio.open(file_path) as src:
        array = src.read(1)
        dst_array, dst_transform, cell_size_m = reproject_array(array, src.transform, src.crs, dst_crs)
    return dst_array, dst_transform, dst_crs, cell_size_m


def point_radius_bbox(lon: float, lat: float, radius_m: float) -> tuple[float, float, float, float]:
    """A small (min_lon, min_lat, max_lon, max_lat) box around a point, sized
    in metres. Used to window optical-imagery reads to just the feature of
    interest (e.g. a lake) rather than a whole AOI that may span a valley
    floor including rivers/other water bodies with a similar NDWI signature."""
    lat_deg = radius_m / 111_000.0
    lon_deg = radius_m / (111_000.0 * math.cos(math.radians(lat)))
    return (lon - lon_deg, lat - lat_deg, lon + lon_deg, lat + lat_deg)


def aoi_representative_point(aoi) -> tuple[float, float]:
    """A single (lat, lon) for an AOI, used by point-based ingestion sources
    (weather, seismic, rainfall). Lakes configure an explicit
    `lake_seed_point` (kept exact, unchanged behavior); AOI types with no
    single named point (e.g. a linear corridor segment) fall back to the
    AOI's centroid, which every AOI already has. `aoi` is duck-typed (needs
    `.config_snapshot` and `.centroid`) to avoid a hard SQLAlchemy dependency
    from this low-level module."""
    seed = aoi.config_snapshot.get("lake_seed_point")
    if seed is not None:
        return seed["lat"], seed["lon"]
    if aoi.centroid is None:
        raise ValueError(f"AOI '{aoi.code}' has no lake_seed_point and no centroid to fall back to")
    centroid = to_shape(aoi.centroid)
    return centroid.y, centroid.x


def slope_representative_point(
    aoi,
    offset_m: float = 1500.0,
    side: str = "left",
    river_wgs84: BaseGeometry | None = None,
) -> tuple[float, float]:
    """A (lat, lon) shifted off a corridor segment's centroid onto the adjacent
    *slope* -- the real landslide failure surface -- for point-based soil
    sampling (SoilGrids), instead of the centroid, which for a road-following
    corridor segment sits on the valley floor next to the river and returns
    unrepresentative alluvial fines (high clay/silt) rather than the thin
    coarse colluvium/regolith of the slopes above.

    PROTOTYPE (option 1). Derives everything from the AOI's own buffer polygon --
    no new DB plumbing, no DEM read.

    `offset_m` defaults to 1500m -- deliberately *larger* than the segment's
    1200m half-width buffer. The point is to move far enough to genuinely clear
    the river and the valley floor onto the slope, so the sample intentionally
    leaves the 2.4km-wide segment footprint (soil on the hazard slope 1.5-2km
    off the road still characterises that segment's slopes; the segment centroid
    is not sacred). There is no "stay inside the boundary" cap.

    Offset direction, in order of preference:
      1. If `river_wgs84` is given (real RiverFeature geometry), search a fan of
         bearings around "straight away from the nearest river point" and pick
         the one whose offset point is *farthest from the whole river line*.
         The fan matters because the Indus is sinuous: a straight 1.5-2km push
         can curve back toward a downstream meander, and maximising distance to
         the entire line avoids skimming it. Directly encodes "move well away
         from the river," robust to the river switching banks along the corridor.
      2. Else offset along the buffer polygon's principal (longest) axis toward
         the chosen `side`. NOTE this corridor's segments are ~1km long but
         buffered +/-1200m, so the polygon is *wider across the corridor than it
         is long* -- its long axis is the cross-corridor (flank) direction, which
         is exactly what we want to move along. This fallback assumes that
         buffer-width >= segment-length; if that ever stops holding, pass the
         river geometry (path 1) instead of relying on it.

    Returns the centroid unchanged (same as `aoi_representative_point`) if the
    AOI has no projected CRS or no usable boundary, so this is always a safe
    drop-in for the soil sampler.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    crs_projected = aoi.config_snapshot.get("crs_projected")
    if crs_projected is None or aoi.boundary is None:
        return aoi_representative_point(aoi)

    boundary_wgs84 = to_shape(aoi.boundary)
    to_proj = Transformer.from_crs("EPSG:4326", crs_projected, always_xy=True)
    to_wgs = Transformer.from_crs(crs_projected, "EPSG:4326", always_xy=True)
    boundary_proj = shapely_transform(lambda x, y, z=None: to_proj.transform(x, y), boundary_wgs84)
    centroid = boundary_proj.centroid
    cx, cy = centroid.x, centroid.y

    def _point_at(direction: np.ndarray, dist: float) -> Point:
        return Point(cx + direction[0] * dist, cy + direction[1] * dist)

    if river_wgs84 is not None:
        river_proj = shapely_transform(lambda x, y, z=None: to_proj.transform(x, y), river_wgs84)
        nearest_river = nearest_points(river_proj, centroid)[0]
        base = np.array([cx - nearest_river.x, cy - nearest_river.y], dtype=float)
        norm = float(np.hypot(*base))
        if norm == 0:
            return aoi_representative_point(aoi)
        base /= norm
        # Fan +/-60deg around "straight away from the river"; pick the offset
        # point that ends up farthest from the whole (sinuous) river line.
        best_pt, best_clearance = None, -1.0
        for deg in range(-60, 61, 10):
            rad = math.radians(deg)
            cos_a, sin_a = math.cos(rad), math.sin(rad)
            rotated = np.array([base[0] * cos_a - base[1] * sin_a, base[0] * sin_a + base[1] * cos_a])
            pt = _point_at(rotated, offset_m)
            clearance = river_proj.distance(pt)
            if clearance > best_clearance:
                best_pt, best_clearance = pt, clearance
        chosen = best_pt
    else:
        # Principal (longest) axis of the buffer = cross-corridor flank
        # direction for this corridor (see docstring). `side` picks which flank.
        rect_coords = list(boundary_proj.minimum_rotated_rectangle.exterior.coords)
        edges = [
            (rect_coords[i], rect_coords[i + 1], math.dist(rect_coords[i], rect_coords[i + 1]))
            for i in range(len(rect_coords) - 1)
        ]
        (ax0, ay0), (ax1, ay1), _ = max(edges, key=lambda e: e[2])
        direction = np.array([ax1 - ax0, ay1 - ay0], dtype=float)
        norm = float(np.hypot(*direction))
        if norm == 0:
            return aoi_representative_point(aoi)
        direction /= norm
        if side == "right":
            direction = -direction
        chosen = _point_at(direction, offset_m)

    lon, lat = to_wgs.transform(chosen.x, chosen.y)
    return lat, lon


def lake_window_bbox(aoi) -> tuple[float, float, float, float]:
    """The small window used by cloud_mask/water_segmentation, centered on the
    AOI's configured lake seed point. `aoi` is duck-typed (just needs
    `.config_snapshot`) to avoid a hard dependency on the SQLAlchemy model
    from this low-level module."""
    seed = aoi.config_snapshot["lake_seed_point"]
    radius_m = aoi.config_snapshot.get("lake_window_radius_m", 1200)
    return point_radius_bbox(seed["lon"], seed["lat"], radius_m)
