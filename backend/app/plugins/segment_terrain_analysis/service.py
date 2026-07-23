"""Orchestrates the segment_terrain_analysis plugin: computes segment-wide
terrain statistics (slope, aspect, curvature, roughness, TPI, relative
relief, flow accumulation, stream presence, topographic wetness index) over
a corridor segment's buffered polygon, writes RasterProduct + TerrainMetric
rows, and publishes segment.terrain.completed.

This is the linear-corridor-segment counterpart to
plugins/dem_hydrology/service.py: that plugin delineates a single watershed
around one lake's pour point (a lake/dam-specific concept that doesn't apply
to a ~1km highway slice), so this is a new orchestration rather than a reuse
of dem_hydrology's service -- but it imports dem_hydrology's real D8 math
functions directly rather than re-implementing them."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import reproject_dem_file
from app.db.models.aoi import AOI
from app.db.models.dem import DEMTile
from app.db.models.metrics import TerrainMetric
from app.db.models.rasters import RasterProduct
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.types import EventPayload, EventType
from app.ingestion.common import active_aois_for_source
from app.plugins.dem_hydrology.core import (
    extract_stream_network,
    flow_accumulation,
    flow_direction_d8,
    hillshade,
    slope_aspect,
)
from app.plugins.segment_terrain_analysis.core import (
    curvature,
    relative_relief_m,
    terrain_position_index,
    terrain_roughness_index,
    topographic_wetness_index,
)

PLUGIN_NAME = "segment_terrain_analysis"
PLUGIN_VERSION = "0.1.0"

# Same rule-of-thumb order of magnitude used by dem_hydrology for a 30m DEM.
STREAM_THRESHOLD_AREA_KM2 = 0.3
TPI_WINDOW_PX = 5


def _write_raster(path: Path, array: np.ndarray, transform, crs, dtype: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
        count=1, dtype=dtype, crs=crs, transform=transform, nodata=np.nan if dtype == "float64" else None,
    ) as dst:
        dst.write(array.astype(dtype), 1)


async def run_segment_terrain_analysis(db: AsyncSession, aoi: AOI, dem_tile: DEMTile) -> dict:
    settings = get_settings()
    dst_crs = aoi.config_snapshot["crs_projected"]

    dem, transform, crs, cell_size_m = reproject_dem_file(dem_tile.file_path, dst_crs)
    dem = np.where(dem <= -9999, np.nan, dem)
    fill_value = np.nanmax(dem) + 1  # keeps nodata cells from ever winning steepest-descent
    dem_filled = np.where(np.isnan(dem), fill_value, dem)

    slope_deg, aspect_deg = slope_aspect(dem_filled, cell_size_m)
    hillshade_arr = hillshade(slope_deg, aspect_deg)
    profile_curv, _plan_curv = curvature(dem_filled, cell_size_m)
    roughness = terrain_roughness_index(dem_filled)
    tpi = terrain_position_index(dem_filled, window_px=TPI_WINDOW_PX)
    flow_dir = flow_direction_d8(dem_filled)
    accum = flow_accumulation(dem_filled, flow_dir)
    threshold_cells = (STREAM_THRESHOLD_AREA_KM2 * 1_000_000) / (cell_size_m**2)
    stream_mask = extract_stream_network(accum, threshold_cells)
    twi = topographic_wetness_index(accum, slope_deg, cell_size_m)

    valid = np.isfinite(dem)
    mean_elevation = float(np.mean(dem[valid])) if valid.any() else None
    mean_slope = float(np.mean(slope_deg[valid])) if valid.any() else 0.0
    max_slope = float(np.max(slope_deg[valid])) if valid.any() else 0.0
    finite_aspect = aspect_deg[valid & np.isfinite(aspect_deg)]
    mean_aspect = float(np.mean(finite_aspect)) if finite_aspect.size else None
    mean_curvature = float(np.mean(profile_curv[valid])) if valid.any() else 0.0
    mean_roughness = float(np.mean(roughness[valid])) if valid.any() else 0.0
    mean_tpi = float(np.mean(tpi[valid])) if valid.any() else 0.0
    relative_relief = relative_relief_m(dem)
    flow_accum_max = float(np.max(accum))
    stream_present = bool(stream_mask.any())
    finite_twi = twi[valid & np.isfinite(twi)]
    mean_twi = float(np.mean(finite_twi)) if finite_twi.size else None

    now = datetime.now(timezone.utc)
    out_dir = Path(settings.data_dir) / aoi.code / "segment_terrain"

    products = {}
    for name, array, dtype in (
        ("dem_slope", slope_deg, "float64"),
        ("dem_aspect", aspect_deg, "float64"),
        ("dem_curvature", profile_curv, "float64"),
        ("dem_roughness", roughness, "float64"),
        ("dem_tpi", tpi, "float64"),
        ("dem_hillshade", hillshade_arr, "float64"),
        ("dem_flow_accum", accum, "float64"),
        ("dem_twi", twi, "float64"),
    ):
        path = out_dir / f"{name}.tif"
        _write_raster(path, array, transform, crs, dtype)
        raster = RasterProduct(
            aoi_id=aoi.id,
            dem_tile_id=dem_tile.id,
            product_type=name,
            file_path=str(path),
            crs=str(crs),
            resolution_m=cell_size_m,
            produced_at=now,
            plugin_name=PLUGIN_NAME,
            plugin_version=PLUGIN_VERSION,
            bbox=dem_tile.bbox,
            metadata_={},
        )
        db.add(raster)
        products[name] = raster
    await db.flush()

    terrain_metric = TerrainMetric(
        aoi_id=aoi.id,
        dem_tile_id=dem_tile.id,
        mean_slope_deg=mean_slope,
        max_slope_deg=max_slope,
        mean_aspect_deg=mean_aspect,
        mean_curvature=mean_curvature,
        mean_roughness_m=mean_roughness,
        mean_tpi_m=mean_tpi,
        relative_relief_m=relative_relief,
        flow_accumulation_max=flow_accum_max,
        stream_network_present=stream_present,
        mean_twi=mean_twi,
        mean_elevation_m=mean_elevation,
        computed_at=now,
    )
    db.add(terrain_metric)
    await db.commit()

    await publish_event(
        db, EventType.SEGMENT_TERRAIN_COMPLETED,
        EventPayload(
            aoi_id=aoi.id,
            data={
                "mean_slope_deg": mean_slope,
                "max_slope_deg": max_slope,
                "relative_relief_m": relative_relief,
                "stream_network_present": stream_present,
            },
        ),
    )

    return {
        "mean_slope_deg": mean_slope,
        "max_slope_deg": max_slope,
        "mean_aspect_deg": mean_aspect,
        "mean_curvature": mean_curvature,
        "mean_roughness_m": mean_roughness,
        "mean_tpi_m": mean_tpi,
        "relative_relief_m": relative_relief,
        "flow_accumulation_max": flow_accum_max,
        "stream_network_present": stream_present,
        "mean_twi": mean_twi,
        "mean_elevation_m": mean_elevation,
    }


async def run_segment_terrain_for_all_active_aois() -> dict[str, dict]:
    """Entry point shared by the admin run-now endpoint. Uses each AOI's most
    recently downloaded DEM tile -- run the copernicus-dem admin trigger first
    if no tile exists yet. Runs against every AOI with copernicus_dem enabled
    (segments and lakes alike, matching dem_hydrology's existing behavior) --
    terrain statistics are meaningful for any polygon AOI, not corridor
    segments exclusively."""
    sessionmaker = get_sessionmaker()
    results: dict[str, dict] = {}
    async with sessionmaker() as db:
        for aoi in await active_aois_for_source(db, "copernicus_dem"):
            latest = await db.execute(
                select(DEMTile).where(DEMTile.aoi_id == aoi.id).order_by(DEMTile.downloaded_at.desc())
            )
            dem_tile = latest.scalars().first()
            if dem_tile is None:
                results[aoi.code] = {"error": "no DEM tile found — run copernicus-dem ingest first"}
                continue
            results[aoi.code] = await run_segment_terrain_analysis(db, aoi, dem_tile)
    return results
