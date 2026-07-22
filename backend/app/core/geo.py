"""CRS reprojection helpers. Rasters are stored in their native CRS (typically
EPSG:4326 for downloaded DEM/satellite products); slope, area, and hydrology
math need equal-area, equal-distance pixels, so plugins reproject into the
AOI's local projected CRS (e.g. EPSG:32643 for Badsawat Lake) before computing."""

import math

import numpy as np
import rasterio
from geoalchemy2.shape import to_shape
from rasterio.warp import Resampling, calculate_default_transform, reproject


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


def lake_window_bbox(aoi) -> tuple[float, float, float, float]:
    """The small window used by cloud_mask/water_segmentation, centered on the
    AOI's configured lake seed point. `aoi` is duck-typed (just needs
    `.config_snapshot`) to avoid a hard dependency on the SQLAlchemy model
    from this low-level module."""
    seed = aoi.config_snapshot["lake_seed_point"]
    radius_m = aoi.config_snapshot.get("lake_window_radius_m", 1200)
    return point_radius_bbox(seed["lon"], seed["lat"], radius_m)
