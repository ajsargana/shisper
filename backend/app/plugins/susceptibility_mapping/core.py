"""Per-pixel landslide susceptibility math.

The segment-level hazard engine collapses every DEM-derived factor to a
segment-wide mean before scoring, so a single 30m cell of near-vertical,
water-gathering slope disappears into the average of ~5,000 tamer pixels.
This module runs the exact same weighted-normalization-over-available-
factors formula as glof_risk_engine.core.compute_risk_score, but evaluated
per pixel: factors that exist as rasters (slope, curvature, roughness, TWI)
contribute their real per-pixel value; everything else (rainfall, lithology,
seismic, ...) contributes its segment-constant value uniformly. Replacing
each raster with its own segment mean therefore reproduces the segment's
hazard score exactly -- the raster is a spatial decomposition of the same
number, not a second, competing model.

Resolution is the DEM's native ~30m (Copernicus GLO-30) -- the maximum real
resolution available for terrain factors here; nothing is interpolated up to
pretend finer detail exists."""

from dataclasses import dataclass

import numpy as np
from rasterio.features import shapes as rasterio_shapes
from scipy import ndimage
from shapely.geometry import shape as shapely_shape
from shapely.ops import unary_union

from app.plugins.glof_risk_engine.core import FactorInput


def normalize_array(raw: np.ndarray, low: float, high: float) -> np.ndarray:
    """Vectorized twin of glof_risk_engine.core.normalize -- linear to [0, 1],
    inverted thresholds (low > high) flip the same way, NaN stays NaN so
    nodata pixels never contribute."""
    if high == low:
        return np.zeros_like(raw)
    score = (raw - low) / (high - low)
    return np.clip(score, 0.0, 1.0)


@dataclass
class SusceptibilityStats:
    mean_score: float
    p95_score: float
    max_score: float
    max_pixel_rowcol: tuple[int, int]
    pct_pixels_at_or_above_elevated: float
    valid_pixel_count: int


def pixel_susceptibility(
    raster_factors: dict[str, np.ndarray],
    constant_factors: list[FactorInput],
    thresholds: dict[str, dict],
    weights: dict[str, float],
) -> np.ndarray:
    """0-100 susceptibility per pixel.

    `raster_factors` maps factor name -> per-pixel raw-value array (all the
    same shape); `constant_factors` carries every remaining factor exactly as
    gather_factors() produced it (unavailable ones count toward total weight
    but not the score, same as the segment engine). A pixel where a raster
    factor is NaN treats that factor as unavailable *for that pixel* --
    mirroring compute_risk_score's per-factor availability, per pixel."""
    shapes = {a.shape for a in raster_factors.values()}
    if len(shapes) > 1:
        raise ValueError(f"raster factors disagree on shape: {sorted(shapes)}")
    shape = shapes.pop()

    weighted_sum = np.zeros(shape, dtype=np.float64)
    available_weight = np.zeros(shape, dtype=np.float64)

    for name, raw in raster_factors.items():
        t = thresholds[name]
        w = weights[name]
        normalized = normalize_array(raw.astype(np.float64), t["low"], t["high"])
        pixel_available = np.isfinite(normalized)
        weighted_sum += np.where(pixel_available, w * normalized, 0.0)
        available_weight += np.where(pixel_available, w, 0.0)

    for f in constant_factors:
        if f.available and f.raw_value is not None:
            t = thresholds[f.name]
            normalized = normalize_array(np.float64(f.raw_value), t["low"], t["high"])
            weighted_sum += f.weight * float(normalized)
            available_weight += f.weight

    with np.errstate(invalid="ignore", divide="ignore"):
        score = 100.0 * weighted_sum / available_weight
    return np.where(available_weight > 0, score, np.nan)


def terrain_pixel_susceptibility(
    raster_factors: dict[str, np.ndarray],
    thresholds: dict[str, dict],
    weights: dict[str, float],
) -> np.ndarray:
    """Terrain-only per-pixel susceptibility on a globally-consistent 0-100
    scale: the same weighted-normalization formula, but evaluated over ONLY
    the per-pixel terrain factors (slope, curvature, TWI; roughness carries
    weight 0 and drops out), renormalized by their own weights.

    This deliberately excludes the segment-constant factors (rainfall,
    lithology, seismic, ...). Those carry ~96.6% of the model weight but are
    identical for every pixel in a segment, so including them painted each
    segment a near-flat color fixed by its constants and drowned the ~3.4% of
    weight that actually varies in space -- the map looked section-wise, not
    per-pixel. Dropping them lets the terrain signal (the only genuinely
    per-pixel information available) span the full 0-100 range, so
    steep/concave/water-gathering cells read as discrete high-susceptibility
    strikes and identical terrain renders the same color in every segment.

    The raster is therefore a distinct terrain-susceptibility product, NOT a
    spatial decomposition of the segment hazard score -- its mean no longer
    equals the segment score. The segment hazard engine, its trained weights,
    and the trigger-responsive what-if simulator (which keeps the full
    formula via pixel_susceptibility) are all untouched."""
    return pixel_susceptibility(raster_factors, [], thresholds, weights)


def refine_grid(transform, shape: tuple[int, int], target_cell_m: float):
    """Same spatial extent and origin as (transform, shape), but at
    `target_cell_m` pixel size -- the grid the 8m DEM is reprojected onto so
    it stays exactly coextensive with the GLO-30-derived rasters used for
    per-pixel void fallback. Requires an axis-aligned (no rotation)
    transform, which every raster in this pipeline has."""
    from rasterio.transform import Affine

    if transform.b != 0 or transform.d != 0:
        raise ValueError("refine_grid requires an axis-aligned transform")
    height, width = shape
    extent_x = abs(transform.a) * width
    extent_y = abs(transform.e) * height
    new_width = max(1, round(extent_x / target_cell_m))
    new_height = max(1, round(extent_y / target_cell_m))
    # Keep the exact extent: distribute it over the new pixel count rather
    # than forcing exactly target_cell_m and shifting the right/bottom edge.
    new_transform = Affine(
        extent_x / new_width, 0.0, transform.c,
        0.0, -(extent_y / new_height), transform.f,
    )
    return new_transform, (new_height, new_width)


def merge_fill(primary: np.ndarray, fallback: np.ndarray) -> tuple[np.ndarray, float]:
    """Fills NaN cells of `primary` from `fallback` (same shape); returns
    (merged, fraction of finite output cells that came from primary). Cells
    NaN in both stay NaN -- a void in both sources is genuinely no-data,
    never fabricated."""
    if primary.shape != fallback.shape:
        raise ValueError(f"shape mismatch: {primary.shape} vs {fallback.shape}")
    primary_valid = np.isfinite(primary)
    merged = np.where(primary_valid, primary, fallback)
    merged_valid = np.isfinite(merged)
    total = int(merged_valid.sum())
    fraction = float(primary_valid.sum() / total) if total else 0.0
    return merged, fraction


@dataclass
class HotspotPolygon:
    geometry: object  # shapely Polygon/MultiPolygon in the score raster's own (projected) CRS -- caller reprojects to WGS84
    mean_score: float
    max_score: float
    pixel_count: int
    area_m2: float


def extract_hotspot_polygons(
    score: np.ndarray, transform, resolution_m: float, threshold: float,
    min_area_m2: float = 500.0, max_polygons: int = 3,
) -> list[HotspotPolygon]:
    """Vectorizes the per-pixel susceptibility raster's contiguous
    above-`threshold` regions into real polygons -- the actual slide-prone
    footprint within a segment, not just a single worst-pixel point
    (`susceptibility_stats`'s hotspot) or the whole 1km segment polygon.

    8-connectivity labeling (`structure=np.ones((3,3))`) treats diagonally-
    touching pixels as the same contiguous patch -- two cells that share
    only a corner are still one physical slope unit at this resolution, not
    two separate ones; 4-connectivity would fragment a single real hazard
    zone into several polygons along any diagonal edge.

    `min_area_m2` filters single- or few-pixel speckle (isolated noisy
    cells crossing the threshold by chance) from being reported as a real
    hotspot -- converted to a pixel-count floor from the raster's own
    resolution so the filter means the same physical area at both 8m (HMA)
    and 30m (GLO-30) resolution, not a fixed pixel count that's 14x more
    area at the coarser resolution.

    Returns at most `max_polygons`, ranked by `max_score` descending (the
    worst real cell inside each region -- the reason to flag it at all) --
    empty when no pixel meets `threshold`, never a fabricated polygon."""
    mask = np.isfinite(score) & (score >= threshold)
    if not mask.any():
        return []

    labeled, num_features = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    min_pixel_count = max(1, int(round(min_area_m2 / (resolution_m ** 2))))

    polys_by_label: dict[int, list] = {}
    for geom, value in rasterio_shapes(labeled.astype(np.int32), mask=mask, transform=transform):
        polys_by_label.setdefault(int(value), []).append(shapely_shape(geom))

    results: list[HotspotPolygon] = []
    for label_id in range(1, num_features + 1):
        region_mask = labeled == label_id
        pixel_count = int(region_mask.sum())
        if pixel_count < min_pixel_count:
            continue
        polys = polys_by_label.get(label_id)
        if not polys:
            continue
        geometry = polys[0] if len(polys) == 1 else unary_union(polys)
        region_scores = score[region_mask]
        results.append(HotspotPolygon(
            geometry=geometry, mean_score=float(np.mean(region_scores)), max_score=float(np.max(region_scores)),
            pixel_count=pixel_count, area_m2=float(pixel_count * resolution_m ** 2),
        ))

    results.sort(key=lambda r: -r.max_score)
    return results[:max_polygons]


def susceptibility_stats(score: np.ndarray, elevated_cutoff: float) -> SusceptibilityStats | None:
    """None when no valid pixels exist (fully-masked raster) rather than a
    fabricated all-zeros row."""
    valid = np.isfinite(score)
    if not valid.any():
        return None
    valid_scores = score[valid]
    max_idx_flat = np.nanargmax(np.where(valid, score, -np.inf))
    row, col = np.unravel_index(max_idx_flat, score.shape)
    return SusceptibilityStats(
        mean_score=float(np.mean(valid_scores)),
        p95_score=float(np.percentile(valid_scores, 95)),
        max_score=float(np.max(valid_scores)),
        max_pixel_rowcol=(int(row), int(col)),
        pct_pixels_at_or_above_elevated=float(100.0 * np.mean(valid_scores >= elevated_cutoff)),
        valid_pixel_count=int(valid.sum()),
    )
