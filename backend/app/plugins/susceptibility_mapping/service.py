"""Orchestrates the susceptibility_mapping plugin: per-pixel landslide
susceptibility raster per corridor segment, clipped to the segment's own
boundary polygon so adjacent segments' rasters mosaic cleanly in the
viewer, plus a SusceptibilityMetric summary row (p95/max + real worst-pixel
hotspot location).

Default (glo30) mode reads the terrain rasters segment_terrain_analysis
already wrote (slope, curvature, roughness, TWI -- same grid, same DEM
reprojection) rather than recomputing them, and evaluates a TERRAIN-ONLY
weighted-normalization score per pixel on a globally-consistent 0-100 scale
(terrain_pixel_susceptibility). The segment-constant factors (rainfall,
lithology, seismic, ...) are deliberately excluded: they carry ~96.6% of the
model weight but are identical for every pixel, so including them flattened
each segment to a single near-uniform color and buried the ~3.4% of weight
that actually varies in space. Terrain-only, identical terrain renders the
same color in every segment and steep/concave/wet cells read as discrete
per-pixel susceptibility strikes. Consequently the raster's mean no longer
equals the segment hazard score -- it is a distinct terrain-susceptibility
product. The segment hazard engine and the trigger-responsive what-if
simulator (full formula) are untouched.

Optional `dem_source: hma_8m` mode (per corridor config) recomputes the
four terrain factor rasters at ~8m from NASA's High Mountain Asia 8m DEM
mosaics (ingestion/hma_dem.py -- real 8m stereo-derived content, unlike
ALOS PALSAR's oversampled "12.5m") with per-pixel fallback to the
GLO-30-derived rasters inside HMA voids; the true-8m fraction is recorded
in the raster's metadata. In this mode the raster's mean only approximates
the segment score (higher-fidelity terrain genuinely differs from GLO-30
means -- disclosed, not hidden). The segment hazard engine itself
deliberately stays on GLO-30 either way (see hma_dem.py's module docstring).

Compute scope is bounded by the corridor's `susceptibility_mapping` config
block (segment_index_start/end) -- per-pixel processing over every segment
of every corridor is deliberately opt-in per range, sized to available
compute, rather than implicit."""

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from geoalchemy2.shape import from_shape, to_shape
from pyproj import Transformer
from rasterio.features import geometry_mask
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely.ops import transform as shapely_transform
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.metrics import SusceptibilityHotspotPolygon, SusceptibilityMetric
from app.db.models.rasters import RasterProduct
from app.db.session import get_sessionmaker
from app.ingestion.common import active_aois_for_source
from app.ingestion.hma_dem import NODATA as HMA_NODATA
from app.ingestion.hma_dem import NOMINAL_RESOLUTION_M as HMA_RESOLUTION_M
from app.ingestion.hma_dem import SOURCE as HMA_SOURCE
from app.ingestion.hma_dem import fetch_hma_tiles_for_bbox
from app.plugins.dem_hydrology.core import flow_accumulation, flow_direction_d8, slope_aspect
from app.plugins.glof_risk_engine.core import compute_risk_score
from app.plugins.landslide_hazard_engine.service import gather_factors
from app.plugins.segment_terrain_analysis.core import (
    curvature,
    terrain_roughness_index,
    topographic_wetness_index,
)
from app.plugins.susceptibility_mapping.core import (
    extract_hotspot_polygons,
    merge_fill,
    pixel_susceptibility,
    refine_grid,
    susceptibility_stats,
    terrain_pixel_susceptibility,
)

PLUGIN_NAME = "susceptibility_mapping"
PLUGIN_VERSION = "0.1.0"

logger = logging.getLogger(__name__)

# Minimum real footprint before a contiguous above-threshold patch is
# reported as its own hotspot -- filters single/few-pixel speckle (isolated
# cells that cross the threshold by chance) at both the 8m (HMA) and 30m
# (GLO-30) resolution alike, since extract_hotspot_polygons converts this to
# a pixel-count floor using each run's own actual resolution_m.
HOTSPOT_MIN_AREA_M2 = 500.0
HOTSPOT_MAX_COUNT = 3

# Hazard-engine factor name -> the terrain raster product it is the
# segment-mean of. Exactly the factors that exist as per-pixel rasters; the
# other 16 factors are genuinely segment-scale measurements (rainfall,
# lithology cell, seismic decay, ...) and stay constant across the raster.
RASTER_BACKED_FACTORS = {
    "slope": "dem_slope",
    "curvature": "dem_curvature",
    "terrain_roughness": "dem_roughness",
    "twi": "dem_twi",
}

# Where the per-pixel terrain factor arrays this run actually scored are
# persisted (at the run's real resolution -- 8m on the HMA path, 30m on the
# GLO-30 fallback), so the live what-if susceptibility endpoint can recompute
# the footprint on the identical grid instead of re-deriving the 8m DEM (a
# multi-second fetch + flow-accumulation) per slider drag. Distinct from the
# GLO-30 dem_* products above, which are always 30m and shared with other
# plugins.
SUSC_TERRAIN_PRODUCT_TYPES = {
    "slope": "susc_terrain_slope",
    "curvature": "susc_terrain_curvature",
    "terrain_roughness": "susc_terrain_roughness",
    "twi": "susc_terrain_twi",
}


async def _latest_raster_product(db: AsyncSession, aoi_id, product_type: str) -> RasterProduct | None:
    result = await db.execute(
        select(RasterProduct)
        .where(RasterProduct.aoi_id == aoi_id, RasterProduct.product_type == product_type)
        .order_by(RasterProduct.produced_at.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


def _segment_mask(aoi: AOI, crs, transform, shape: tuple[int, int]) -> np.ndarray:
    """True inside the segment's boundary polygon (reprojected into the
    raster's CRS), False outside -- the DEM tile covers the segment plus a
    2km fetch buffer, and un-clipped rasters would overlap neighbors."""
    boundary_wgs84 = to_shape(aoi.boundary)
    to_raster_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    boundary_proj = shapely_transform(lambda x, y, z=None: to_raster_crs.transform(x, y), boundary_wgs84)
    return ~geometry_mask([boundary_proj], out_shape=shape, transform=transform, invert=False)


def _mosaic_hma_dem_onto_grid(
    tile_paths: list[Path], dst_transform, dst_shape: tuple[int, int], dst_crs
) -> np.ndarray:
    """Reprojects every HMA tile onto the target grid (bilinear -- a
    continuous elevation field, not a class raster), merging by
    first-finite-wins; NaN survives only where no tile has data."""
    dem = np.full(dst_shape, np.nan, dtype=np.float64)
    for path in tile_paths:
        with rasterio.open(path) as src:
            tile_dst = np.full(dst_shape, np.nan, dtype=np.float64)
            reproject(
                source=rasterio.band(src, 1),
                destination=tile_dst,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                src_nodata=src.nodata if src.nodata is not None else HMA_NODATA,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
        dem = np.where(np.isnan(dem), tile_dst, dem)
    return dem


def _terrain_factor_arrays_from_dem(dem: np.ndarray, cell_size_m: float) -> dict[str, np.ndarray]:
    """The same four factor rasters segment_terrain_analysis derives from
    GLO-30, computed with the same core math functions -- only the input DEM
    (and therefore the real information content) differs. Void cells come
    back NaN in every factor so the per-pixel GLO-30 fallback can fill them."""
    valid = np.isfinite(dem)
    fill_value = np.nanmax(dem) + 1  # keeps voids from ever winning steepest-descent
    dem_filled = np.where(valid, dem, fill_value)

    slope_deg, _aspect_deg = slope_aspect(dem_filled, cell_size_m)
    profile_curv, _plan_curv = curvature(dem_filled, cell_size_m)
    roughness = terrain_roughness_index(dem_filled)
    flow_dir = flow_direction_d8(dem_filled)
    accum = flow_accumulation(dem_filled, flow_dir)
    twi = topographic_wetness_index(accum, slope_deg, cell_size_m)

    nanmask = np.where(valid, 1.0, np.nan)
    return {
        "slope": slope_deg * nanmask,
        "curvature": profile_curv * nanmask,
        "terrain_roughness": roughness * nanmask,
        "twi": twi * nanmask,
    }


async def _hma_8m_factor_arrays(
    aoi: AOI, glo30_arrays: dict[str, np.ndarray], glo30_transform, crs
) -> tuple[dict[str, np.ndarray], object, float, float] | None:
    """(factor arrays, transform, cell_size_m, true-8m fraction) on the
    ~8m-refined grid, or None when no HMA tile covers this segment (caller
    stays on the GLO-30 path and says so). Fallback filling uses the
    GLO-30-derived factor rasters resampled onto the fine grid -- per pixel,
    so a partial void doesn't discard the surrounding real 8m detail."""
    glo30_shape = next(iter(glo30_arrays.values())).shape
    bounds_native = rasterio.transform.array_bounds(glo30_shape[0], glo30_shape[1], glo30_transform)
    bbox_4326 = transform_bounds(crs, "EPSG:4326", *bounds_native)

    # A failure to reach Earthdata (transient network/auth blip -- this host's
    # network is flaky) is functionally "no 8m HMA tile available right now":
    # degrade to the GLO-30 path like any other no-coverage case instead of
    # letting the exception abort the whole corridor batch mid-run.
    try:
        tile_paths = await asyncio.to_thread(fetch_hma_tiles_for_bbox, bbox_4326)
    except Exception as exc:  # noqa: BLE001 -- any HMA-fetch failure -> GLO-30 fallback
        logger.warning("HMA tile fetch failed for %s (%s); falling back to GLO-30", aoi.code, exc)
        return None
    if not tile_paths:
        return None

    fine_transform, fine_shape = refine_grid(glo30_transform, glo30_shape, HMA_RESOLUTION_M)
    cell_size_m = abs(fine_transform.a)

    dem = _mosaic_hma_dem_onto_grid(tile_paths, fine_transform, fine_shape, crs)
    if not np.isfinite(dem).any():
        return None
    hires_arrays = _terrain_factor_arrays_from_dem(dem, cell_size_m)

    merged: dict[str, np.ndarray] = {}
    hma_fraction = 1.0
    for name, hires in hires_arrays.items():
        coarse_on_fine = np.full(fine_shape, np.nan, dtype=np.float64)
        reproject(
            source=glo30_arrays[name],
            destination=coarse_on_fine,
            src_transform=glo30_transform,
            src_crs=crs,
            dst_transform=fine_transform,
            dst_crs=crs,
            src_nodata=np.nan,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        merged[name], fraction = merge_fill(hires, coarse_on_fine)
        hma_fraction = min(hma_fraction, fraction)

    return merged, fine_transform, cell_size_m, hma_fraction


async def run_susceptibility_mapping(db: AsyncSession, aoi: AOI) -> dict:
    settings = get_settings()
    thresholds = aoi.config_snapshot["landslide_hazard_thresholds"]
    weights = aoi.config_snapshot["landslide_hazard_weights"]
    cutoffs = aoi.config_snapshot["landslide_hazard_level_cutoffs"]
    cfg = aoi.config_snapshot.get("susceptibility_mapping") or {}

    raster_arrays: dict[str, np.ndarray] = {}
    ref = None  # (transform, crs, resolution_m, dem_tile_id)
    for factor_name, product_type in RASTER_BACKED_FACTORS.items():
        product = await _latest_raster_product(db, aoi.id, product_type)
        if product is None:
            return {"error": f"no '{product_type}' raster yet -- run segment-terrain first"}
        with rasterio.open(product.file_path) as src:
            raster_arrays[factor_name] = src.read(1)
            if ref is None:
                ref = (src.transform, src.crs, product.resolution_m, product.dem_tile_id)

    transform, crs, resolution_m, dem_tile_id = ref
    shapes = {a.shape for a in raster_arrays.values()}
    if len(shapes) > 1:
        return {"error": f"terrain rasters disagree on grid shape {sorted(shapes)} -- re-run segment-terrain"}

    dem_source = "glo30_terrain_rasters"
    hma_fraction = None
    if cfg.get("dem_source") == "hma_8m":
        hires = await _hma_8m_factor_arrays(aoi, raster_arrays, transform, crs)
        if hires is None:
            dem_source = "glo30_terrain_rasters (hma_8m requested, no HMA coverage/credentials)"
        else:
            raster_arrays, transform, resolution_m, hma_fraction = hires
            dem_source = f"{HMA_SOURCE}+glo30_void_fallback"

    factors = await gather_factors(db, aoi)
    # The segment-level result on the full factor set -- reused for this
    # raster's confidence_pct (same data availability). The susceptibility
    # score itself is terrain-only (below), so its mean deliberately no
    # longer equals this segment score.
    segment_result = compute_risk_score(factors, cutoffs)

    # Two deliberately separate per-pixel scores:
    #
    #  * terrain_score -- terrain-only, globally-consistent 0-100. This is the
    #    draped RASTER: it excludes the segment-constant factors (~96.6% of
    #    the model weight, identical for every pixel) that otherwise flattened
    #    each segment to one color, so the raster shows real per-pixel terrain
    #    variation. See terrain_pixel_susceptibility.
    #
    #  * full_score -- the full-model per-pixel score (all factors, same as
    #    the segment engine), used ONLY for the stats, the "% >= elevated"
    #    metric, and the vectorized hotspot POLYGONS. These stay on the
    #    original scale so the risk cutoffs (elevated 50, ...) keep meaning
    #    exactly what they always did: renormalizing terrain-only onto 0-100
    #    would push ~2/3 of pixels past a cutoff calibrated for the ~15-54
    #    full-model range and falsely flag the whole corridor "elevated".
    #
    # (The what-if simulator endpoint keeps the full formula too, so its
    # rainfall/seismic sliders still move the footprint.)
    inside = _segment_mask(aoi, crs, transform, next(iter(raster_arrays.values())).shape)
    terrain_score = np.where(inside, terrain_pixel_susceptibility(raster_arrays, thresholds, weights), np.nan)

    constant_factors = [f for f in factors if f.name not in RASTER_BACKED_FACTORS]
    full_score = np.where(inside, pixel_susceptibility(raster_arrays, constant_factors, thresholds, weights), np.nan)

    stats = susceptibility_stats(full_score, elevated_cutoff=float(cutoffs["elevated"]))
    if stats is None:
        return {"error": "segment mask left no valid pixels -- boundary/raster grid mismatch"}

    now = datetime.now(timezone.utc)
    out_path = Path(settings.data_dir) / aoi.code / "susceptibility" / "susceptibility.tif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path, "w", driver="GTiff", height=terrain_score.shape[0], width=terrain_score.shape[1],
        count=1, dtype="float64", crs=crs, transform=transform, nodata=np.nan,
    ) as dst:
        dst.write(terrain_score, 1)

    # Persist the exact per-pixel terrain factor rasters this run scored, at
    # its real resolution, so the live what-if endpoint recomputes on the same
    # grid (same crs/transform/nodata as the susceptibility raster; NaN voids
    # preserved). These are the true 8m HMA-derived arrays on the hma_8m path.
    for factor_name, product_type in SUSC_TERRAIN_PRODUCT_TYPES.items():
        arr = raster_arrays[factor_name].astype(np.float64)
        factor_path = out_path.parent / f"terrain_{factor_name}.tif"
        with rasterio.open(
            factor_path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
            count=1, dtype="float64", crs=crs, transform=transform, nodata=np.nan,
        ) as dst:
            dst.write(arr, 1)
        db.add(RasterProduct(
            aoi_id=aoi.id, dem_tile_id=dem_tile_id, product_type=product_type,
            file_path=str(factor_path), crs=str(crs), resolution_m=resolution_m,
            produced_at=now, plugin_name=PLUGIN_NAME, plugin_version=PLUGIN_VERSION,
            bbox=aoi.boundary, metadata_={"dem_source": dem_source, "hma_pixel_fraction": hma_fraction},
        ))

    row, col = stats.max_pixel_rowcol
    x, y = rasterio.transform.xy(transform, row, col)
    to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    hotspot_lon, hotspot_lat = to_wgs84.transform(x, y)

    # The actual footprint(s) of the segment's real hazard zone(s), not just
    # this single worst-pixel point -- see extract_hotspot_polygons's own
    # docstring. Reprojected to WGS84 the same way the segment boundary mask
    # was (shapely_transform + this same Transformer), so they overlay
    # correctly against the corridor's other WGS84 geometry layers.
    hotspots = extract_hotspot_polygons(
        full_score, transform, resolution_m, threshold=float(cutoffs["elevated"]),
        min_area_m2=HOTSPOT_MIN_AREA_M2, max_polygons=HOTSPOT_MAX_COUNT,
    )
    hotspots_wgs84 = [
        (shapely_transform(lambda x, y, z=None: to_wgs84.transform(x, y), h.geometry), h)
        for h in hotspots
    ]

    # WGS84 bounds stored at write time so the corridor-wide endpoint can
    # return 50 segments' overlay rectangles without opening 50 GeoTIFFs.
    native_bounds = rasterio.transform.array_bounds(terrain_score.shape[0], terrain_score.shape[1], transform)
    west, south, east, north = transform_bounds(crs, "EPSG:4326", *native_bounds)

    raster = RasterProduct(
        aoi_id=aoi.id,
        dem_tile_id=dem_tile_id,
        product_type="susceptibility",
        file_path=str(out_path),
        crs=str(crs),
        resolution_m=resolution_m,
        produced_at=now,
        plugin_name=PLUGIN_NAME,
        plugin_version=PLUGIN_VERSION,
        bbox=aoi.boundary,
        metadata_={
            "confidence_pct": segment_result.confidence_pct,
            "bounds_wgs84": {"west": west, "south": south, "east": east, "north": north},
            "dem_source": dem_source,
            # Fraction of finite pixels whose terrain factors came from the
            # true-8m DEM (None on the glo30 path) -- so "8m raster" is
            # never claimed for a segment that's mostly void-fallback.
            "hma_pixel_fraction": hma_fraction,
        },
    )
    db.add(raster)
    await db.flush()

    metric = SusceptibilityMetric(
        aoi_id=aoi.id,
        raster_product_id=raster.id,
        mean_score=stats.mean_score,
        p95_score=stats.p95_score,
        max_score=stats.max_score,
        max_score_hotspot_lat=hotspot_lat,
        max_score_hotspot_lon=hotspot_lon,
        pct_pixels_at_or_above_elevated=stats.pct_pixels_at_or_above_elevated,
        valid_pixel_count=stats.valid_pixel_count,
        resolution_m=resolution_m,
        confidence_pct=segment_result.confidence_pct,
        method_version=PLUGIN_VERSION,
        computed_at=now,
    )
    db.add(metric)
    await db.flush()

    for rank, (geom_wgs84, h) in enumerate(hotspots_wgs84, start=1):
        db.add(
            SusceptibilityHotspotPolygon(
                susceptibility_metric_id=metric.id, rank=rank, mean_score=h.mean_score, max_score=h.max_score,
                area_m2=h.area_m2, pixel_count=h.pixel_count, geom=from_shape(geom_wgs84, srid=4326),
            )
        )
    await db.commit()

    return {
        "mean_score": stats.mean_score,
        "p95_score": stats.p95_score,
        "max_score": stats.max_score,
        "hotspot": {"lat": hotspot_lat, "lon": hotspot_lon},
        "hotspot_polygons": [
            {"rank": rank, "mean_score": h.mean_score, "max_score": h.max_score, "area_m2": h.area_m2}
            for rank, (_geom, h) in enumerate(hotspots_wgs84, start=1)
        ],
        "pct_pixels_at_or_above_elevated": stats.pct_pixels_at_or_above_elevated,
        "valid_pixel_count": stats.valid_pixel_count,
        "resolution_m": resolution_m,
        "confidence_pct": segment_result.confidence_pct,
        "dem_source": dem_source,
        "hma_pixel_fraction": hma_fraction,
    }


def segment_in_configured_range(config_snapshot: dict) -> bool:
    """True when this segment AOI falls inside its corridor's configured
    susceptibility range. A corridor with no `susceptibility_mapping` block
    (or `enabled: false`) processes nothing -- per-pixel work is opt-in.
    Missing start/end default to the open end of the corridor."""
    cfg = config_snapshot.get("susceptibility_mapping") or {}
    if not cfg.get("enabled", False):
        return False
    segment_index = config_snapshot.get("segment_index")
    if segment_index is None:
        return False
    start = cfg.get("segment_index_start", 1)
    end = cfg.get("segment_index_end")
    return segment_index >= start and (end is None or segment_index <= end)


async def run_susceptibility_for_all_active_segments() -> dict[str, dict]:
    """Entry point shared by the admin run-now endpoint. Scoped to corridor
    segment AOIs inside their corridor's configured segment range."""
    sessionmaker = get_sessionmaker()
    results: dict[str, dict] = {}
    async with sessionmaker() as db:
        for aoi in await active_aois_for_source(db, "copernicus_dem"):
            if "corridor_code" not in aoi.config_snapshot:
                continue
            if not segment_in_configured_range(aoi.config_snapshot):
                continue
            # One segment's failure (e.g. a transient Earthdata blip that
            # escapes the HMA fallback) must not abort the whole batch and
            # leave the remaining segments stale -- record it and continue.
            # Each run_susceptibility_mapping commits its own segment, so
            # everything processed before a failure is already persisted.
            try:
                results[aoi.code] = await run_susceptibility_mapping(db, aoi)
            except Exception as exc:  # noqa: BLE001 -- isolate per-segment failures
                logger.exception("susceptibility_mapping failed for %s", aoi.code)
                await db.rollback()
                results[aoi.code] = {"error": f"{type(exc).__name__}: {exc}"}
    return results
