"""Nodata-safe HMA 8m terrain + hydrology for an arbitrary corridor-segment-
shaped AOI.

Mirrors the exact core math of segment_terrain_analysis / dem_hydrology /
hydrology_analysis, but reprojects the HMA DEM with its -9999 voids masked to
NaN *before* warping (passed as src/dst nodata). The shared
core.geo.reproject_dem_file does not do this -- harmless for GLO-30 land tiles
(no voids), but on HMA's strongly-rotated native->UTM regrid a naive bilinear
warp smears voids into fake intermediate elevations that slip past a
`<= -9999` mask and blow relief/drainage up by an order of magnitude.

No SEGMENT_TERRAIN_COMPLETED event is published (unlike the live wrapper), so
callers -- the L2->8m recalibration and the offline weight-calibration's
feature extraction -- don't cascade a live re-score per AOI. Returns a
dem_source tag; `fetch_hma_dem_tile_for_aoi` returns None where no HMA tile
covers the AOI so callers can fall back to GLO-30 and say so.
"""

import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from geoalchemy2.shape import from_shape, to_shape
from pyproj import Transformer
from rasterio.mask import mask as rasterio_mask
from rasterio.merge import merge as rasterio_merge
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds
from shapely.geometry import box, mapping
from shapely.ops import transform as shapely_transform
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.dem import DEMTile
from app.db.models.geology import SoilProperties
from app.db.models.metrics import HydrologyAnalysisMetric, LandCoverMetric, RainfallMetric, TerrainMetric
from app.ingestion.copernicus_dem import _buffered_bbox
from app.ingestion.hma_dem import NODATA as HMA_NODATA
from app.ingestion.hma_dem import NOMINAL_RESOLUTION_M, SOURCE as HMA_SOURCE, fetch_hma_tiles_for_bbox
from app.plugins.dem_hydrology.core import (
    extract_stream_network,
    flow_accumulation,
    flow_direction_d8,
    slope_aspect,
)
from app.plugins.hydrology_analysis.core import (
    drainage_density_km_km2,
    flash_flood_susceptibility_index,
    hydrologic_soil_group,
    runoff_curve_number,
    runoff_potential_category,
    toe_erosion_proxy,
)
from app.plugins.segment_terrain_analysis.core import (
    curvature,
    relative_relief_m,
    terrain_position_index,
    terrain_roughness_index,
    topographic_wetness_index,
)

logger = logging.getLogger(__name__)

TPI_WINDOW_PX = 5
STREAM_THRESHOLD_AREA_KM2 = 0.3


def reproject_dem_nodata_safe(dem_path: str, dst_crs: str) -> tuple[np.ndarray, float]:
    with rasterio.open(dem_path) as src:
        arr = src.read(1).astype("float64")
        arr = np.where(arr <= HMA_NODATA + 1.0, np.nan, arr)
        dst_transform, dw, dh = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds)
        dst = np.full((dh, dw), np.nan, dtype="float64")
        reproject(
            source=arr, destination=dst,
            src_transform=src.transform, src_crs=src.crs,
            dst_transform=dst_transform, dst_crs=dst_crs,
            src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear,
        )
    return dst, abs(dst_transform.a)


async def fetch_hma_dem_tile_for_aoi(db: AsyncSession, aoi: AOI, buffer_km: float = 2.0) -> DEMTile | None:
    """Mosaic the HMA tiles covering the AOI's buffered bbox (downloading any
    not cached), clip to that bbox in the tiles' own projected CRS, persist a
    DEMTile(source=hma). None when no HMA tile covers the AOI (outside HMA)."""
    import asyncio

    settings = get_settings()
    bbox = _buffered_bbox(aoi, buffer_km)  # 4326
    tile_paths = await asyncio.to_thread(fetch_hma_tiles_for_bbox, bbox)
    if not tile_paths:
        return None

    srcs = [rasterio.open(p) for p in tile_paths]
    try:
        hma_crs = srcs[0].crs
        proj_bounds = transform_bounds("EPSG:4326", hma_crs, *bbox)
        # windowed merge: only the buffered-bbox window is read from each tile,
        # keeping peak memory ~the clip size. A full-tile merge decompresses
        # every intersecting HMA 8m tile (multi-GB each) at once and exhausts
        # container RAM on multi-tile AOIs.
        mosaic, mtransform = rasterio_merge(srcs, bounds=proj_bounds)
        meta = srcs[0].meta.copy()
        meta.update(driver="GTiff", height=mosaic.shape[1], width=mosaic.shape[2], transform=mtransform)
        out_dir = Path(settings.data_dir) / aoi.code / "dem"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "hma_8m.tif"
        with rasterio.open(out_path, "w", **meta) as dst:
            dst.write(mosaic)
    finally:
        for s in srcs:
            s.close()

    tile = DEMTile(
        aoi_id=aoi.id, source=HMA_SOURCE, file_path=str(out_path),
        resolution_m=NOMINAL_RESOLUTION_M, bbox=from_shape(box(*bbox), srid=4326),
        downloaded_at=datetime.now(timezone.utc),
    )
    db.add(tile)
    await db.commit()
    await db.refresh(tile)
    return tile


async def _latest(db, model, aoi_id, order_col):
    return (
        await db.execute(select(model).where(model.aoi_id == aoi_id).order_by(order_col.desc()).limit(1))
    ).scalar_one_or_none()


async def write_hma_terrain_and_hydrology(db: AsyncSession, aoi: AOI, dem_tile: DEMTile) -> dict:
    """Compute + persist TerrainMetric and HydrologyAnalysisMetric for `aoi`
    from the HMA `dem_tile`, nodata-safe, same core math as the live plugins.
    No events published."""
    dst_crs = aoi.config_snapshot["crs_projected"]
    dem, cell = reproject_dem_nodata_safe(dem_tile.file_path, dst_crs)
    if not np.isfinite(dem).any():
        raise ValueError(f"HMA clip all-void for {aoi.code}")
    fill = np.nanmax(dem) + 1
    demf = np.where(np.isnan(dem), fill, dem)

    slope_deg, aspect_deg = slope_aspect(demf, cell)
    profile_curv, _ = curvature(demf, cell)
    roughness = terrain_roughness_index(demf)
    tpi = terrain_position_index(demf, window_px=TPI_WINDOW_PX)
    flow_dir = flow_direction_d8(demf)
    accum = flow_accumulation(demf, flow_dir)
    threshold_cells = (STREAM_THRESHOLD_AREA_KM2 * 1_000_000) / (cell**2)
    stream_mask = extract_stream_network(accum, threshold_cells)
    twi = topographic_wetness_index(accum, slope_deg, cell)

    valid = np.isfinite(dem)
    finite_aspect = aspect_deg[valid & np.isfinite(aspect_deg)]
    finite_twi = twi[valid & np.isfinite(twi)]
    mean_slope = float(np.mean(slope_deg[valid]))
    now = datetime.now(timezone.utc)

    db.add(TerrainMetric(
        aoi_id=aoi.id, dem_tile_id=dem_tile.id,
        mean_slope_deg=mean_slope, max_slope_deg=float(np.max(slope_deg[valid])),
        mean_aspect_deg=float(np.mean(finite_aspect)) if finite_aspect.size else None,
        mean_curvature=float(np.mean(profile_curv[valid])),
        mean_roughness_m=float(np.mean(roughness[valid])),
        mean_tpi_m=float(np.mean(tpi[valid])),
        relative_relief_m=relative_relief_m(dem),
        flow_accumulation_max=float(np.max(accum)),
        stream_network_present=bool(stream_mask.any()),
        mean_twi=float(np.mean(finite_twi)) if finite_twi.size else None,
        mean_elevation_m=float(np.mean(dem[valid])), computed_at=now,
    ))

    # hydrology on the same nodata-safe DEM
    from app.plugins.hydrology_analysis.service import _distance_to_nearest_river_m

    to_proj = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    boundary_proj = shapely_transform(lambda x, y, z=None: to_proj.transform(x, y), to_shape(aoi.boundary))
    drainage = drainage_density_km_km2(stream_mask, cell, boundary_proj.area)

    # None for non-corridor-segment training AOIs (no linked river geometry);
    # the calibration re-derives toe_erosion inline from its own regional river
    # pull, so a None here only affects this stored metric's toe field.
    dist_river = await _distance_to_nearest_river_m(db, aoi)
    toe = toe_erosion_proxy(dist_river, mean_slope) if dist_river is not None else None

    rainfall = await _latest(db, RainfallMetric, aoi.id, RainfallMetric.computed_at)
    soil = await _latest(db, SoilProperties, aoi.id, SoilProperties.fetched_at)
    land_cover = await _latest(db, LandCoverMetric, aoi.id, LandCoverMetric.fetched_at)
    curve_number = runoff_category = None
    if soil is not None and soil.clay_pct is not None and land_cover is not None:
        try:
            curve_number = runoff_curve_number(land_cover.dominant_class_code, hydrologic_soil_group(soil.clay_pct))
            runoff_category = runoff_potential_category(curve_number)
        except ValueError:
            pass
    score, conf = flash_flood_susceptibility_index(
        rainfall_7d_mm=rainfall.rainfall_7d_mm if rainfall else None,
        drainage_density=drainage, mean_slope_deg=mean_slope, curve_number=curve_number,
    )
    db.add(HydrologyAnalysisMetric(
        aoi_id=aoi.id, distance_to_river_m=dist_river, drainage_density_km_km2=drainage,
        runoff_curve_number=curve_number, runoff_potential_category=runoff_category,
        toe_erosion_proxy=toe, flash_flood_susceptibility_score=score, confidence_pct=conf,
        method="hydrology_analysis/0.1.0+hma8m", computed_at=now,
    ))
    await db.commit()
    return {"dem_source": "hma_8m", "mean_slope_deg": mean_slope, "drainage_density_km_km2": drainage, "toe_erosion_proxy": toe}
