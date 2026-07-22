"""Orchestrates the hydrology_analysis plugin: composes real outputs already
produced by other plugins/ingestion modules for a segment (TerrainMetric's
slope, RainfallMetric's 7-day total, SoilProperties' clay fraction,
LandCoverMetric's dominant class) with a fresh DEM-derived stream network
(drainage density) and real OSM river geometry (distance to nearest river)
into this layer's own metrics -- distinct from Layer 2's segment_terrain_analysis
and not a substitute for the eventual landslide hazard engine (M8)."""

from datetime import datetime, timezone

import numpy as np
from geoalchemy2.shape import to_shape
from pyproj import Transformer
from shapely.ops import transform as shapely_transform
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.geo import reproject_dem_file
from app.db.models.aoi import AOI
from app.db.models.corridor import CorridorSegment
from app.db.models.dem import DEMTile
from app.db.models.geology import SoilProperties
from app.db.models.hydrology_features import RiverFeature
from app.db.models.metrics import HydrologyAnalysisMetric, LandCoverMetric, RainfallMetric, TerrainMetric
from app.db.session import get_sessionmaker
from app.ingestion.common import active_aois_for_source
from app.plugins.dem_hydrology.core import extract_stream_network, flow_accumulation, flow_direction_d8
from app.plugins.hydrology_analysis.core import (
    drainage_density_km_km2,
    flash_flood_susceptibility_index,
    hydrologic_soil_group,
    runoff_curve_number,
    runoff_potential_category,
    toe_erosion_proxy,
)

PLUGIN_NAME = "hydrology_analysis"
PLUGIN_VERSION = "0.1.0"
STREAM_THRESHOLD_AREA_KM2 = 0.3


async def _latest(db: AsyncSession, model, aoi_id, order_col) -> object | None:
    result = await db.execute(
        select(model).where(model.aoi_id == aoi_id).order_by(order_col.desc()).limit(1)
    )
    return result.scalar_one_or_none()


async def _distance_to_nearest_river_m(db: AsyncSession, aoi: AOI) -> float | None:
    segment = (
        await db.execute(select(CorridorSegment).where(CorridorSegment.aoi_id == aoi.id))
    ).scalar_one_or_none()
    if segment is None:
        return None

    rivers = (
        await db.execute(select(RiverFeature).where(RiverFeature.corridor_id == segment.corridor_id))
    ).scalars().all()
    if not rivers:
        return None

    dst_crs = aoi.config_snapshot["crs_projected"]
    to_projected = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    boundary_proj = shapely_transform(lambda x, y, z=None: to_projected.transform(x, y), to_shape(aoi.boundary))

    min_distance = None
    for river in rivers:
        river_proj = shapely_transform(lambda x, y, z=None: to_projected.transform(x, y), to_shape(river.geom))
        distance = boundary_proj.distance(river_proj)
        if min_distance is None or distance < min_distance:
            min_distance = distance
    return min_distance


async def _drainage_density(db: AsyncSession, aoi: AOI) -> float:
    dem_tile = (
        await db.execute(
            select(DEMTile).where(DEMTile.aoi_id == aoi.id).order_by(DEMTile.downloaded_at.desc()).limit(1)
        )
    ).scalar_one_or_none()
    if dem_tile is None:
        return 0.0

    dst_crs = aoi.config_snapshot["crs_projected"]
    dem, _transform, _crs, cell_size_m = reproject_dem_file(dem_tile.file_path, dst_crs)
    dem = np.where(dem <= -9999, np.nan, dem)
    fill_value = np.nanmax(dem) + 1
    dem_filled = np.where(np.isnan(dem), fill_value, dem)

    flow_dir = flow_direction_d8(dem_filled)
    accum = flow_accumulation(dem_filled, flow_dir)
    threshold_cells = (STREAM_THRESHOLD_AREA_KM2 * 1_000_000) / (cell_size_m**2)
    stream_mask = extract_stream_network(accum, threshold_cells)

    boundary_proj = shapely_transform(
        lambda x, y, z=None: Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True).transform(x, y),
        to_shape(aoi.boundary),
    )
    return drainage_density_km_km2(stream_mask, cell_size_m, boundary_proj.area)


async def run_hydrology_analysis(db: AsyncSession, aoi: AOI) -> dict:
    terrain = await _latest(db, TerrainMetric, aoi.id, TerrainMetric.computed_at)
    rainfall = await _latest(db, RainfallMetric, aoi.id, RainfallMetric.computed_at)
    soil = await _latest(db, SoilProperties, aoi.id, SoilProperties.fetched_at)
    land_cover = await _latest(db, LandCoverMetric, aoi.id, LandCoverMetric.fetched_at)

    distance_to_river_m = await _distance_to_nearest_river_m(db, aoi)
    drainage_density = await _drainage_density(db, aoi)

    curve_number = None
    runoff_category = None
    if soil is not None and soil.clay_pct is not None and land_cover is not None:
        hsg = hydrologic_soil_group(soil.clay_pct)
        try:
            curve_number = runoff_curve_number(land_cover.dominant_class_code, hsg)
            runoff_category = runoff_potential_category(curve_number)
        except ValueError:
            pass

    toe_erosion = None
    if distance_to_river_m is not None and terrain is not None:
        toe_erosion = toe_erosion_proxy(distance_to_river_m, terrain.mean_slope_deg)

    score, confidence_pct = flash_flood_susceptibility_index(
        rainfall_7d_mm=rainfall.rainfall_7d_mm if rainfall else None,
        drainage_density=drainage_density,
        mean_slope_deg=terrain.mean_slope_deg if terrain else None,
        curve_number=curve_number,
    )

    now = datetime.now(timezone.utc)
    metric = HydrologyAnalysisMetric(
        aoi_id=aoi.id,
        distance_to_river_m=distance_to_river_m,
        drainage_density_km_km2=drainage_density,
        runoff_curve_number=curve_number,
        runoff_potential_category=runoff_category,
        toe_erosion_proxy=toe_erosion,
        flash_flood_susceptibility_score=score,
        confidence_pct=confidence_pct,
        method=f"{PLUGIN_NAME}/{PLUGIN_VERSION}",
        computed_at=now,
    )
    db.add(metric)
    await db.commit()

    return {
        "distance_to_river_m": distance_to_river_m,
        "drainage_density_km_km2": drainage_density,
        "runoff_curve_number": curve_number,
        "runoff_potential_category": runoff_category,
        "toe_erosion_proxy": toe_erosion,
        "flash_flood_susceptibility_score": score,
        "confidence_pct": confidence_pct,
    }


async def run_hydrology_analysis_for_all_active_aois() -> dict[str, dict]:
    sessionmaker = get_sessionmaker()
    results: dict[str, dict] = {}
    async with sessionmaker() as db:
        for aoi in await active_aois_for_source(db, "copernicus_dem"):
            results[aoi.code] = await run_hydrology_analysis(db, aoi)
    return results
