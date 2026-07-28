"""Per-training-point factor extraction: runs the real ingestion/plugin
pipeline (DEM, terrain incl. TWI, hydrology, forest-loss, lithology) against
each ephemeral training AOI, reconstructs the real historical
rainfall/seismic/freeze-thaw/soil-moisture/NDVI-BSI factors at the point's
reference date (reusing backtest.py's functions unmodified), and computes
fault/road/river proximity corridor-agnostically (see aoi_provisioning.py's
module docstring for why).

toe_erosion_proxy needs the same corridor-agnostic treatment as fault/road
distance, for the same reason: `hydrology_analysis.service
._distance_to_nearest_river_m` looks up the AOI's `CorridorSegment` row
first, but ephemeral training-point AOIs deliberately have none (see
aoi_provisioning.py's docstring), so it always returns None and
`run_hydrology_analysis` silently produces a None `toe_erosion_proxy` for
every training point regardless of terrain -- confirmed live: 0% available
across the first 87 points of a real run. Recomputed here directly from a
corridor-agnostic nearest-river distance instead.

insar_deformation stays unavailable here, deliberately -- unlike
backtest.py's bounded 11-event corridor backtest, this script's regional
training set size is open-ended (however many real COOLR positives + generated
negatives a run asks for), and HyP3 job submission is a targeted, bounded
action (see backtest.py's module docstring), not something to fire once per
training point.

Genuinely slow and network-heavy per point -- DEM download, two Hansen GFC
band fetches, a GLiM spatial join, an Open-Meteo Archive call, a USGS FDSN
window query, a Sentinel-2 STAC query, an SMAP day-search, and up to
FREEZE_THAW_LOOKBACK_DAYS (30) individual ERA5/CDS day-fetches (reused from
backtest.py, same real cost that module already has per historical event).
Budget accordingly -- this is why train_landslide_weights.py's
--n-positives/--n-negatives dry-run caps exist."""

import logging

from geoalchemy2.shape import to_shape
from shapely.geometry import Point
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.aoi import AOI
from app.db.session import get_sessionmaker
from app.db.models.geology import FaultTrace
from app.db.models.hydrology_features import RiverFeature
from app.db.models.road_features import RoadFeature
from app.ingestion.copernicus_dem import fetch_dem_for_aoi
from app.ingestion.hma_terrain import fetch_hma_dem_tile_for_aoi, write_hma_terrain_and_hydrology
from app.ingestion.forest_loss import fetch_forest_loss_for_aoi
from app.ingestion.lithology import fetch_lithology_for_aoi
from app.plugins.hydrology_analysis.core import toe_erosion_proxy
from app.plugins.hydrology_analysis.service import run_hydrology_analysis
from app.plugins.landslide_hazard_engine.backtest import (
    _historical_ndvi_bsi_factors,
    _historical_rainfall_factors,
    _historical_seismic_score,
    _historical_slope_stability_factor,
    _historical_soil_moisture,
    _historical_thaw_depth,
)
from app.plugins.landslide_hazard_engine.service import (
    _deforestation_history,
    _hydrology_factors,
    _lithology_susceptibility,
    _terrain_factors,
)
from app.plugins.segment_terrain_analysis.service import run_segment_terrain_analysis
from scripts.landslide_training.sampling import SamplePoint, _nearest_distance_km, haversine_km

logger = logging.getLogger(__name__)

HISTORICAL_DENSITY_RADIUS_KM = 5.0


async def _faults_roads_and_rivers_in_bbox(
    db: AsyncSession, bbox: tuple[float, float, float, float]
) -> tuple[list, list, list]:
    """All FaultTrace/RoadFeature/RiverFeature geometries whose bbox
    intersects `bbox`, across every corridor_id -- not just the
    pseudo-training-corridor's own rows (see aoi_provisioning.py's module
    docstring)."""
    min_lon, min_lat, max_lon, max_lat = bbox
    faults = (await db.execute(select(FaultTrace))).scalars().all()
    roads = (await db.execute(select(RoadFeature))).scalars().all()
    rivers = (await db.execute(select(RiverFeature))).scalars().all()

    def _intersects(geom) -> bool:
        g_min_lon, g_min_lat, g_max_lon, g_max_lat = geom.bounds
        return not (g_max_lon < min_lon or g_min_lon > max_lon or g_max_lat < min_lat or g_min_lat > max_lat)

    fault_geoms = [to_shape(f.geom) for f in faults]
    road_geoms = [to_shape(r.geom) for r in roads]
    river_geoms = [to_shape(r.geom) for r in rivers]
    return (
        [g for g in fault_geoms if _intersects(g)],
        [g for g in road_geoms if _intersects(g)],
        [g for g in river_geoms if _intersects(g)],
    )


def _count_prior_inventory_events(
    point: SamplePoint, inventory: list[SamplePoint], radius_km: float
) -> float:
    """Point-in-time historical-inventory density: count of real COOLR events
    within `radius_km` of `point` that occurred STRICTLY BEFORE this point's
    reference date, excluding the point's own event.

    `inventory` is the full, uncapped regional COOLR catalog (real events),
    NOT this training run's own +/- labelled sample set. Sourcing it that way
    -- plus the strict temporal cutoff -- removes two leakage paths that a
    naive "count nearby positives in the sample set" has:
      1. temporal look-ahead: without the `< reference_date` bound a
         "historical" density could count a neighbour that failed *after* the
         point being scored;
      2. label self-reference: deriving density from the eval set's own
         positive labels (rather than the independent real inventory) makes
         the feature a near-proxy for the +/- split it's being validated
         against, inflating both its calibrated weight and the CV AUC.
    This mirrors how the live engine (`_historical_landslide_density`) and the
    corridor backtest (`_historical_landslide_density_excluding_self`) already
    source this factor -- a real inventory lookup, not the sample set. Because
    it now depends only on fixed real-inventory facts (locations + dates), it
    is also safe to compute before the CV split (no cross-fold leak).

    A point with no `reference_date` returns 0.0 -- a temporal cutoff is
    meaningless without one, matching `resimulate_event`'s own no-date skip."""
    if point.reference_date is None:
        return 0.0
    return float(sum(
        1 for ev in inventory
        if ev.point_id != point.point_id
        and ev.reference_date is not None
        and ev.reference_date < point.reference_date
        and haversine_km(point.lat, point.lon, ev.lat, ev.lon) <= radius_km
    ))


async def extract_features_for_point(
    db: AsyncSession,
    aoi: AOI,
    point: SamplePoint,
    density_inventory: list[SamplePoint],
    fault_geoms_4326: list,
    road_geoms_4326: list,
    river_geoms_4326: list,
    dem_source: str = "glo30",
) -> dict:
    """Returns a flat {factor_name: raw_value} dict covering all live
    hazard-engine factor names, plus point_id/label/reference_date. Missing
    values are real None, never a silent zero-fill (matches
    compute_risk_score's own "unavailable != 0" handling)."""
    crs_projected = aoi.config_snapshot["crs_projected"]
    reference_year = point.reference_date.year if point.reference_date else None

    # Terrain (+ hydrology) DEM source. hma_8m: real NASA HMA 8m where it
    # covers this point, nodata-safe (see app/ingestion/hma_terrain.py), with
    # GLO-30 fallback wherever HMA doesn't reach (much of the wider training
    # region is inside HMA, but its SW/E edges are not). glo30: original 30m
    # path for every point.
    dem_used = "glo30"
    if dem_source == "hma_8m":
        # writes BOTH TerrainMetric and HydrologyAnalysisMetric, nodata-safe,
        # no SEGMENT_TERRAIN_COMPLETED cascade. Any HMA failure -- no tile covers
        # the point, an all-void clip (the buffered bbox lands entirely in HMA's
        # -9999 voids), or a transient Earthdata blip on this flaky network --
        # degrades this point to the GLO-30 path rather than dropping the
        # training sample, the same fallback the susceptibility service uses.
        #
        # All HMA DB work runs in its own short-lived session (with its own AOI
        # instance -- create_training_aoi already committed the row) so that an
        # HMA failure can never poison this point's main `db` session. Reusing
        # `db` after a failed HMA write left its connection outside SQLAlchemy's
        # async greenlet context, so the GLO-30 fallback's very first query died
        # with MissingGreenlet and the whole point was dropped. The HMA
        # metrics/DEMTile are committed there (expire_on_commit=False), so the
        # later _terrain_factors(db, ...) read sees them across sessions.
        try:
            async with get_sessionmaker()() as hma_db:
                hma_aoi = (await hma_db.execute(select(AOI).where(AOI.id == aoi.id))).scalar_one()
                hma_tile = await fetch_hma_dem_tile_for_aoi(hma_db, hma_aoi)
                if hma_tile is not None:
                    await write_hma_terrain_and_hydrology(hma_db, hma_aoi, hma_tile)
                    dem_used = "hma_8m"
        except Exception:  # noqa: BLE001 -- fall back to GLO-30 for this point on any HMA failure
            logger.warning("HMA terrain failed for %s; falling back to GLO-30", point.point_id, exc_info=True)
    if dem_used == "glo30":
        dem_tile = await fetch_dem_for_aoi(db, aoi)
        await run_segment_terrain_analysis(db, aoi, dem_tile)
        try:
            await run_hydrology_analysis(db, aoi)
        except Exception:  # noqa: BLE001 -- one point's hydrology failure shouldn't abort the whole training run
            logger.warning("hydrology analysis failed for %s", point.point_id, exc_info=True)
    logger.info("%s terrain dem_source=%s", point.point_id, dem_used)

    try:
        await fetch_forest_loss_for_aoi(db, aoi, reference_year=reference_year)
    except Exception:  # noqa: BLE001 -- see above; forest loss stays unavailable for this point, not fatal
        logger.warning("forest loss fetch failed for %s", point.point_id, exc_info=True)

    try:
        await fetch_lithology_for_aoi(db, aoi)
    except Exception:  # noqa: BLE001 -- lithology stays unavailable for this point, not fatal
        logger.warning("lithology fetch failed for %s", point.point_id, exc_info=True)

    terrain = await _terrain_factors(db, aoi.id)
    hydrology = await _hydrology_factors(db, aoi.id)
    deforestation, _ = await _deforestation_history(db, aoi.id)
    lithology, _ = await _lithology_susceptibility(db, aoi.id)

    point_geom = Point(point.lon, point.lat)
    fault_km = _nearest_distance_km(point_geom, fault_geoms_4326, crs_projected)
    road_km = _nearest_distance_km(point_geom, road_geoms_4326, crs_projected)
    river_km = _nearest_distance_km(point_geom, river_geoms_4326, crs_projected)
    mean_slope_deg = terrain["slope"][0]
    toe_erosion = (
        toe_erosion_proxy(river_km * 1000.0, mean_slope_deg)
        if river_km is not None and mean_slope_deg is not None
        else None
    )

    reference_date = point.reference_date
    rainfall = await _historical_rainfall_factors(db, aoi, point.lat, point.lon, reference_date)
    seismic = await _historical_seismic_score(aoi, point.lat, point.lon, reference_date)
    soil_moisture, _soil_moisture_source = await _historical_soil_moisture(point.lat, point.lon, reference_date)
    thaw_depth, _thaw_depth_source, _proxy_index = await _historical_thaw_depth(
        db, aoi, point.lat, point.lon, reference_date, rainfall, soil_moisture
    )
    slope_stability_fs, _stability_source = await _historical_slope_stability_factor(
        db, aoi, terrain["slope"][0], thaw_depth, soil_moisture
    )
    ndvi_bsi = await _historical_ndvi_bsi_factors(aoi, point.lat, point.lon, reference_date)
    density = _count_prior_inventory_events(point, density_inventory, HISTORICAL_DENSITY_RADIUS_KM)

    raw_values: dict[str, float | None] = {
        "slope": terrain["slope"][0],
        "curvature": terrain["curvature"][0],
        "terrain_roughness": terrain["terrain_roughness"][0],
        "relative_relief": terrain["relative_relief"][0],
        "twi": terrain["twi"][0],
        "rainfall_7d": rainfall["rainfall_7d"],
        "monthly_rainfall_anomaly": rainfall["monthly_rainfall_anomaly"],
        "drainage_density": hydrology["drainage_density"][0],
        "toe_erosion_proxy": toe_erosion,
        "insar_deformation": None,  # deliberately unbuilt here -- see module docstring
        "freeze_thaw_frequency": thaw_depth,  # active-layer thaw depth (meters), same factor slot -- see backtest.py's _historical_thaw_depth
        "slope_stability_factor": slope_stability_fs,  # infinite-slope factor of safety -- see backtest.py's _historical_slope_stability_factor
        "deforestation_history": deforestation,
        "lithology_susceptibility": lithology,
        "seismic_activity": seismic,
        "distance_to_fault_km": fault_km,
        "road_proximity_km": road_km,
        "historical_landslide_density": density,
        "soil_moisture": soil_moisture,
        "vegetation_loss": ndvi_bsi["vegetation_loss"],
        "bare_soil_index": ndvi_bsi["bare_soil_index"],
    }

    return {
        "point_id": point.point_id,
        "label": point.label,
        "reference_date": reference_date.isoformat() if reference_date else None,
        "lat": point.lat,
        "lon": point.lon,
        **raw_values,
    }
