"""NDWI (McFeeters 1996) water segmentation: (green - nir) / (green + nir),
Otsu-thresholded over cloud-free pixels, then vectorized to the polygon
nearest the AOI's configured lake seed point (rather than every water body
found in the scene — rivers, ponds, shadowed slopes can all pass the NDWI
threshold)."""

import numpy as np
from rasterio.features import shapes as raster_shapes
from shapely.geometry import Point, shape as shapely_shape
from skimage.filters import threshold_otsu


def compute_ndwi(green: np.ndarray, nir: np.ndarray) -> np.ndarray:
    green = green.astype(np.float64)
    nir = nir.astype(np.float64)
    denom = green + nir
    with np.errstate(divide="ignore", invalid="ignore"):
        ndwi = np.where(denom != 0, (green - nir) / denom, 0.0)
    return ndwi


def water_mask_otsu(ndwi: np.ndarray, valid_mask: np.ndarray) -> tuple[np.ndarray, float]:
    """`valid_mask` is True where the pixel is usable (not cloud-obscured).
    Returns (water_mask, threshold_used). Falls back to the textbook NDWI>0
    threshold if there are too few valid pixels for Otsu to be meaningful.

    The Otsu threshold is floored at 0.0 (McFeeters' 1996 standard "is water"
    cutoff): over a small mountain-valley window Otsu can pick a negative
    threshold that also captures wet ground, shadow, and thin cloud residue,
    merging the lake with the surrounding terrain — confirmed empirically
    against live Shisper Lake scenes (the platform's original AOI), where an
    unfloored Otsu threshold produced a single connected blob spanning the
    lake and the adjacent Hunza river; the same failure mode is expected at
    Badsawat Lake against the Ishkoman river but hasn't been re-confirmed
    there yet. Flooring at the literature default trades some scene-to-scene
    adaptivity for a segmentation that stays anchored to "the lake," not
    "the lake plus whatever else looked similarly damp this week.\""""
    valid_values = ndwi[valid_mask]
    if valid_values.size < 100 or np.allclose(valid_values, valid_values[0]):
        threshold = 0.0
    else:
        threshold = max(0.0, float(threshold_otsu(valid_values)))
    water = (ndwi > threshold) & valid_mask
    return water, threshold


def polygon_nearest_point(mask: np.ndarray, transform, point_xy: tuple[float, float]):
    """Vectorizes `mask` and returns the polygon closest to `point_xy` (same
    CRS as `transform`), or None if the mask has no water pixels at all."""
    polygons = [
        shapely_shape(geom)
        for geom, value in raster_shapes(mask.astype(np.uint8), mask=mask, transform=transform)
        if value == 1
    ]
    if not polygons:
        return None
    point = Point(point_xy)
    return min(polygons, key=lambda p: p.distance(point))
