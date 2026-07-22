"""Composites every real, instrumented per-segment layer (terrain incl. TWI,
rainfall, soil moisture, vegetation/bare-soil change, deforestation history,
lithology, hydrology, InSAR deformation, seismic activity, real fault and
road distance, historical landslide reports, freeze-thaw frequency) into one
per-segment landslide hazard score, via the exact same
weighted-normalization-over-available-factors formula as glof_risk_engine
(reused directly, not reimplemented -- the math is identical, only the
factor set differs).

freeze_thaw_frequency (real ERA5 data, added post-launch after the
historical backtest -- see backtest.py -- found two real events neither
rainfall nor any other factor could explain) was the 16th factor, added on
top of the original 15. Four more were added afterward: topographic wetness
index (twi, folded into `_terrain_factors` -- derived from data already
fetched for the other terrain factors, no new ingestion needed),
deforestation_history (Hansen Global Forest Change, ingestion/forest_loss.py),
lithology_susceptibility (GLiM, explicitly disclosed as a coarse ~50km-grid
signal -- see ingestion/lithology.py's module docstring for why a finer
regional source wasn't available), and road_proximity_km (OSM roads,
ingestion/osm_roads.py -- disclosed near-constant for corridor segments
themselves, see `_distance_to_nearest_road_km`'s docstring). That's 20
factors total. `slope_stability_factor` (real infinite-slope factor of
safety, `_slope_stability_factor`) was added as the 21st on 2026-07-19,
reusing this module's own live slope and freeze-thaw-depth values -- all
21 real and instrumented (STUB_BACKED_FACTORS stays empty -- see its own
comment for why it's kept as an extension point rather than removed).

Weights for these newest factors are calibratable via the offline
regional-training pipeline in scripts/landslide_training/ rather than
hand-guessed alone -- see docs/research/landslide_hazard_factors_literature_review.md's
"Additional Research" section for the methodology and why L2-logistic
regression was chosen over a full ML model swap.

Scoped to corridor segment AOIs only (identified by `corridor_code` in
config_snapshot) -- lake AOIs don't carry `landslide_hazard_thresholds`/
`landslide_hazard_weights`, so every entry point here explicitly skips them
rather than crashing on a missing config key."""

import math
from datetime import datetime, timedelta, timezone

from geoalchemy2.shape import to_shape
from pyproj import Transformer
from shapely.ops import transform as shapely_transform
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.geo import aoi_representative_point
from app.db.models.aoi import AOI
from app.db.models.corridor import CorridorSegment
from app.db.models.geology import FaultTrace, LithologyMetric
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.models.insar import InSARDeformationMetric
from app.db.models.metrics import (
    ForestLossMetric,
    HydrologyAnalysisMetric,
    RainfallMetric,
    SoilMoistureMetric,
    TerrainMetric,
)
from app.db.models.rasters import RasterProduct
from app.db.models.risk import Alert, RiskAssessment, RiskFactorContribution
from app.db.models.road_features import RoadFeature
from app.db.models.seismic import SeismicAOIRelevance, SeismicEvent
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.registry import on_event
from app.events.types import EventPayload, EventType
from app.plugins.glof_risk_engine.core import FactorInput, compute_risk_score
from app.plugins.landslide_hazard_engine.shadow_model import compute_shadow_score
from app.plugins.landslide_hazard_engine.thaw_depth import historical_slope_stability_factor, historical_thaw_depth
from app.plugins.rainfall_analysis.service import FORECAST_HORIZON_HOURS, compute_rainfall_forecast_metrics

PLUGIN_NAME = "landslide_hazard_engine"
PLUGIN_VERSION = "0.1.0"

# COOLR interferograms below this coherence are decorrelated (vegetation,
# snow, or genuinely no return) -- the displacement number is not trustworthy
# at that point, so InSAR is reported unavailable for the segment rather than
# feeding in a noisy value. 0.3 is a standard real InSAR quality cutoff, not
# a fitted threshold.
MIN_INSAR_COHERENCE = 0.3

# No factor is stub-backed as of this version. distance_to_fault_km was the
# last one, unblocked by the real GEM Global Active Faults Database;
# lithology_susceptibility landed real-but-coarse (GLiM, disclosed via
# `data_source`) rather than stub-backed -- it always returns a value (or a
# disclosed None for water/ice/no-data classes), it just isn't fine-grained.
# Kept as an extension point, not deleted, since a genuinely blocked future
# factor (e.g. a finer per-segment lithology source, if one is ever found)
# could still land here.
STUB_BACKED_FACTORS: tuple[str, ...] = ()


def _is_corridor_segment(aoi: AOI) -> bool:
    return "corridor_code" in aoi.config_snapshot


async def _latest(db: AsyncSession, model, aoi_id, order_col):
    result = await db.execute(select(model).where(model.aoi_id == aoi_id).order_by(order_col.desc()).limit(1))
    return result.scalar_one_or_none()


async def _terrain_factors(db: AsyncSession, aoi_id) -> dict[str, tuple[float | None, datetime | None]]:
    terrain = await _latest(db, TerrainMetric, aoi_id, TerrainMetric.computed_at)
    if terrain is None:
        return {
            "slope": (None, None), "curvature": (None, None),
            "terrain_roughness": (None, None), "relative_relief": (None, None),
            "twi": (None, None),
        }
    as_of = terrain.computed_at
    return {
        "slope": (terrain.mean_slope_deg, as_of),
        "curvature": (terrain.mean_curvature, as_of),
        "terrain_roughness": (terrain.mean_roughness_m, as_of),
        "relative_relief": (terrain.relative_relief_m, as_of),
        # None on genuinely flat terrain (see segment_terrain_analysis's
        # `topographic_wetness_index` docstring) -- unavailable, not 0.
        "twi": (terrain.mean_twi, as_of),
    }


async def _rainfall_factors(db: AsyncSession, aoi_id) -> dict[str, tuple[float | None, datetime | None]]:
    rainfall = await _latest(db, RainfallMetric, aoi_id, RainfallMetric.computed_at)
    if rainfall is None:
        return {"rainfall_7d": (None, None), "monthly_rainfall_anomaly": (None, None)}
    as_of = rainfall.computed_at
    return {"rainfall_7d": (rainfall.rainfall_7d_mm, as_of), "monthly_rainfall_anomaly": (rainfall.monthly_anomaly_pct, as_of)}


async def _rainfall_factors_forecast(
    db: AsyncSession, aoi: AOI, horizon_hours: int,
) -> dict[str, tuple[float | None, datetime | None]]:
    """Substitutes the SAME two rainfall_analysis outputs `_rainfall_factors`
    reads (rainfall_7d, monthly_rainfall_anomaly) with Open-Meteo's own
    forecast precipitation projected `horizon_hours` ahead instead of
    observed -- see `compute_rainfall_forecast_metrics`. Slotted into the
    identical `rainfall_7d`/`monthly_rainfall_anomaly` factor names so the
    live-calibrated weight and low/high normalization bounds for those two
    factors apply unchanged to the projected values."""
    forecast = await compute_rainfall_forecast_metrics(db, aoi, horizon_hours)
    if forecast is None:
        return {"rainfall_7d": (None, None), "monthly_rainfall_anomaly": (None, None)}
    as_of = forecast["forecast_issued_at"]
    return {
        "rainfall_7d": (forecast["rainfall_forecast_mm"], as_of),
        "monthly_rainfall_anomaly": (forecast["projected_monthly_anomaly_pct"], as_of),
    }


async def _soil_moisture(db: AsyncSession, aoi_id) -> tuple[float | None, datetime | None]:
    result = await db.execute(
        select(SoilMoistureMetric)
        .where(SoilMoistureMetric.aoi_id == aoi_id, SoilMoistureMetric.source == "smap_9km")
        .order_by(SoilMoistureMetric.observed_at.desc())
        .limit(1)
    )
    metric = result.scalar_one_or_none()
    if metric is None:
        return None, None
    return metric.soil_moisture_m3m3, metric.observed_at


async def _deforestation_history(db: AsyncSession, aoi_id) -> tuple[float | None, datetime | None]:
    """Cumulative tree-cover loss (Hansen GFC) within the configured
    lookback window -- a static reference layer (fetched_at, not a
    computed_at cadence), same "no row yet = unavailable" pattern as
    soil_moisture."""
    metric = await _latest(db, ForestLossMetric, aoi_id, ForestLossMetric.fetched_at)
    if metric is None:
        return None, None
    return metric.cumulative_loss_pct_within_lookback, metric.fetched_at


async def _lithology_susceptibility(db: AsyncSession, aoi_id) -> tuple[float | None, datetime | None]:
    """None both when no LithologyMetric row exists yet, and when a row
    exists but its raw class has no defined susceptibility score (e.g.
    water/ice/no-data classes -- see ingestion/lithology.py's lookup table)
    -- both are genuinely "no signal," not distinguished further here."""
    metric = await _latest(db, LithologyMetric, aoi_id, LithologyMetric.fetched_at)
    if metric is None:
        return None, None
    return metric.susceptibility_score, metric.fetched_at


async def _latest_raster_metric(
    db: AsyncSession, aoi_id, product_type: str, metadata_key: str
) -> tuple[float | None, datetime | None]:
    result = await db.execute(
        select(RasterProduct)
        .where(RasterProduct.aoi_id == aoi_id, RasterProduct.product_type == product_type)
        .order_by(RasterProduct.produced_at.desc())
        .limit(1)
    )
    raster = result.scalar_one_or_none()
    if raster is None:
        return None, None
    return raster.metadata_.get(metadata_key), raster.produced_at


async def _hydrology_factors(db: AsyncSession, aoi_id) -> dict[str, tuple[float | None, datetime | None]]:
    hydro = await _latest(db, HydrologyAnalysisMetric, aoi_id, HydrologyAnalysisMetric.computed_at)
    if hydro is None:
        return {"drainage_density": (None, None), "toe_erosion_proxy": (None, None)}
    as_of = hydro.computed_at
    return {"drainage_density": (hydro.drainage_density_km_km2, as_of), "toe_erosion_proxy": (hydro.toe_erosion_proxy, as_of)}


async def _insar_deformation_mm(db: AsyncSession, aoi_id) -> tuple[float | None, datetime | None]:
    result = await db.execute(
        select(InSARDeformationMetric)
        .where(InSARDeformationMetric.aoi_id == aoi_id)
        .order_by(InSARDeformationMetric.computed_at.desc())
        .limit(1)
    )
    metric = result.scalar_one_or_none()
    if metric is None or metric.coherence_mean is None or metric.coherence_mean < MIN_INSAR_COHERENCE:
        return None, None
    return abs(metric.mean_los_displacement_mm), metric.computed_at


async def _seismic_activity_score(db: AsyncSession, aoi_id) -> float | None:
    """Real magnitude/distance/time-decayed shaking intensity -- same real
    decay formula as glof_risk_engine's factor of the same name, a real
    landslide trigger in this seismically active corridor too.

    Zero real qualifying earthquakes found near this segment recently is a
    genuine measurement (USGS was actually queried, real magnitude/radius
    filters applied, real answer: none) -- not missing data. Returning 0.0
    here (available=True) rather than None matches how
    `_historical_landslide_density` already treats a real zero count, and
    is only correct because USGS ingestion is run corridor-wide as a batch
    (see `ingest_usgs_earthquakes_for_all_active_aois`), so by the time the
    hazard engine runs, every active AOI has genuinely been checked."""
    since = datetime.now(timezone.utc) - timedelta(days=30)
    result = await db.execute(
        select(SeismicEvent, SeismicAOIRelevance.distance_km)
        .join(SeismicAOIRelevance, SeismicAOIRelevance.seismic_event_id == SeismicEvent.id)
        .where(SeismicAOIRelevance.aoi_id == aoi_id, SeismicEvent.occurred_at >= since)
    )
    rows = result.all()
    if not rows:
        return 0.0

    now = datetime.now(timezone.utc)
    total = 0.0
    for event, distance_km in rows:
        magnitude_component = max(0.0, min(1.0, (event.magnitude - 4.0) / 3.0))
        distance_decay = math.exp(-distance_km / 100.0)
        days_since = (now - event.occurred_at).total_seconds() / 86400.0
        time_decay = math.exp(-days_since / 30.0)
        total += magnitude_component * distance_decay * time_decay
    return min(1.0, total)


async def _distance_to_nearest_fault_km(db: AsyncSession, aoi: AOI) -> float | None:
    """Real distance to the nearest GEM Global Active Faults trace, in the
    corridor's own projected CRS -- same pattern as hydrology_analysis's
    `_distance_to_nearest_river_m`."""
    segment = (await db.execute(select(CorridorSegment).where(CorridorSegment.aoi_id == aoi.id))).scalar_one_or_none()
    if segment is None:
        return None

    faults = (await db.execute(select(FaultTrace).where(FaultTrace.corridor_id == segment.corridor_id))).scalars().all()
    if not faults:
        return None

    dst_crs = aoi.config_snapshot["crs_projected"]
    to_projected = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    boundary_proj = shapely_transform(lambda x, y, z=None: to_projected.transform(x, y), to_shape(aoi.boundary))

    min_distance_m = None
    for fault in faults:
        fault_proj = shapely_transform(lambda x, y, z=None: to_projected.transform(x, y), to_shape(fault.geom))
        distance = boundary_proj.distance(fault_proj)
        if min_distance_m is None or distance < min_distance_m:
            min_distance_m = distance
    return min_distance_m / 1000.0


async def _distance_to_nearest_road_km(db: AsyncSession, aoi: AOI) -> float | None:
    """Real distance to the nearest ingested OSM road (RoadFeature) -- exact
    structural mirror of `_distance_to_nearest_fault_km` above (same
    CorridorSegment lookup, same reprojected min-distance geometry pattern).

    Disclosed limitation: for a corridor segment, this will be near-constant
    (~0 to the segment's own buffer width) since every segment AOI is itself
    centered on the road it monitors -- the factor has real discriminative
    power for the regional training points used in offline weight
    calibration (scripts/landslide_training/), which range from directly-on-
    a-road to many km away. Still wired into gather_factors() for corridor
    segments too, for consistency and because a genuinely flat/near-zero
    live value is honest, not broken."""
    segment = (await db.execute(select(CorridorSegment).where(CorridorSegment.aoi_id == aoi.id))).scalar_one_or_none()
    if segment is None:
        return None

    roads = (await db.execute(select(RoadFeature).where(RoadFeature.corridor_id == segment.corridor_id))).scalars().all()
    if not roads:
        return None

    dst_crs = aoi.config_snapshot["crs_projected"]
    to_projected = Transformer.from_crs("EPSG:4326", dst_crs, always_xy=True)
    boundary_proj = shapely_transform(lambda x, y, z=None: to_projected.transform(x, y), to_shape(aoi.boundary))

    min_distance_m = None
    for road in roads:
        road_proj = shapely_transform(lambda x, y, z=None: to_projected.transform(x, y), to_shape(road.geom))
        distance = boundary_proj.distance(road_proj)
        if min_distance_m is None or distance < min_distance_m:
            min_distance_m = distance
    return min_distance_m / 1000.0


async def _historical_landslide_density(db: AsyncSession, aoi_id) -> float:
    """Count of real COOLR historical events whose nearest segment is this
    one -- sparse by nature (5 real events across ~90 segments corridor-wide
    at last ingestion), so most segments genuinely score 0, not a sign of
    missing data. Always available (0 is a real count, not a missing value)."""
    result = await db.execute(
        select(func.count()).select_from(HistoricalLandslideEvent).where(
            HistoricalLandslideEvent.nearest_segment_aoi_id == aoi_id
        )
    )
    return float(result.scalar_one())


async def _freeze_thaw_depth_m(
    db: AsyncSession, aoi: AOI, lat: float, lon: float, rainfall: dict[str, float | None], real_soil_moisture: float | None,
) -> tuple[float | None, datetime | None]:
    """Real active-layer thaw depth (simplified Stefan equation) for "now" --
    `historical_thaw_depth` (`thaw_depth.py`, the same real model this
    codebase's offline regional calibration trains `freeze_thaw_frequency`
    against) called with `event_date=now`, replacing a real, live-verified
    bug: `landslide_hazard_thresholds.freeze_thaw_frequency`
    (`unit: active_layer_thaw_depth_m`, 0-3m) was already calibrated against
    this depth model, but this factor slot's live computation, until now,
    still returned an unrelated freeze-thaw CYCLE-COUNT (0-30ish real ERA5
    freeze-thaw days per month) -- silently normalized against a threshold
    meant for meters of depth, so any real segment with as few as 3
    freeze-thaw days already saturated this factor to maximum hazard
    regardless of anything physically real.

    Tested empirically whether keeping cycle-count as a *second*, separate
    calibration factor alongside the depth model helped accuracy on the
    157-point regional set -- it didn't (Gradient Boosting scored
    bit-for-bit identical, 0.939 AUC / 0.832 recall, with or without it) --
    so it's retired here rather than kept alongside the real fix.

    No single `as_of` instant applies -- a 90-day antecedent-window
    aggregate, same convention as the other rolling-aggregate factors
    below."""
    depth_m, _source, _proxy_index = await historical_thaw_depth(
        db, aoi, lat, lon, datetime.now(timezone.utc), rainfall, real_soil_moisture,
    )
    return depth_m, None


async def _slope_stability_factor(
    db: AsyncSession, aoi: AOI, slope_deg: float | None, depth_m: float | None, real_soil_moisture: float | None,
) -> tuple[float | None, datetime | None]:
    """Live infinite-slope factor of safety for "now" -- `historical_slope_
    stability_factor` (`thaw_depth.py`, the same real model the offline
    regional calibration's `slope_stability_factor` trains against) called
    with this segment's live slope and `_freeze_thaw_depth_m` depth.

    Fixes a real, live-verified gap found while wiring up the shadow
    Gradient Boosting score: `thakot_dasu_kkh.yaml` already carries a real
    calibrated `slope_stability_factor` weight (0.076, from the kkh172patch3
    fit), but `gather_factors()` never actually computed this factor for a
    live segment -- so that weight budget was silently inert for every real
    corridor score until now, the same class of bug as the earlier
    freeze_thaw_frequency mismatch (a real calibrated weight pointing at a
    factor slot nothing ever populated).

    No single `as_of` instant applies, same as `_freeze_thaw_depth_m` (whose
    depth this reuses as its own failure-plane-depth input)."""
    fs, _source = await historical_slope_stability_factor(db, aoi, slope_deg, depth_m, real_soil_moisture)
    return fs, None


async def gather_factors(db: AsyncSession, aoi: AOI) -> list[FactorInput]:
    rainfall = await _rainfall_factors(db, aoi.id)
    return await _gather_factors_impl(db, aoi, rainfall)


async def gather_factors_forecast(
    db: AsyncSession, aoi: AOI, horizon_hours: int = FORECAST_HORIZON_HOURS,
) -> list[FactorInput]:
    """Same 21-factor set, same calibrated weights/thresholds as
    gather_factors(), except rainfall_7d/monthly_rainfall_anomaly are
    substituted with Open-Meteo's own forecast precipitation projected
    `horizon_hours` ahead (see `_rainfall_factors_forecast`) instead of
    observed.

    Every other factor -- terrain, lithology, historical density, soil
    moisture, freeze-thaw depth, slope stability, etc. -- is NOT forecastable
    with any real data source wired up yet (freeze-thaw's Stefan-equation
    model runs on ERA5 *reanalysis*, which has no future values -- see
    `_freeze_thaw_depth_m`) and is carried forward at its current live value,
    same posture as a static reference layer. This is a real v1
    simplification, disclosed here rather than hidden: only the two directly
    weather-forecast-driven factors are actually projected forward; the
    resulting score answers "what would today's hazard score look like if
    the forecast rainfall materializes," not a full physically-projected
    forecast."""
    rainfall = await _rainfall_factors_forecast(db, aoi, horizon_hours)
    return await _gather_factors_impl(db, aoi, rainfall)


async def _gather_factors_impl(
    db: AsyncSession, aoi: AOI, rainfall: dict[str, tuple[float | None, datetime | None]],
) -> list[FactorInput]:
    thresholds = aoi.config_snapshot["landslide_hazard_thresholds"]
    weights = aoi.config_snapshot["landslide_hazard_weights"]

    terrain = await _terrain_factors(db, aoi.id)
    hydrology = await _hydrology_factors(db, aoi.id)
    seismic_activity = await _seismic_activity_score(db, aoi.id)
    distance_to_fault_km = await _distance_to_nearest_fault_km(db, aoi)
    distance_to_road_km = await _distance_to_nearest_road_km(db, aoi)
    historical_landslide_density = await _historical_landslide_density(db, aoi.id)
    soil_moisture = await _soil_moisture(db, aoi.id)

    lat, lon = aoi_representative_point(aoi)
    # Freeze-thaw depth is never projected forward (its Stefan-equation model
    # runs on ERA5 reanalysis, which has no future values -- see
    # gather_factors_forecast's docstring), so it's always driven by the
    # CURRENT observed rainfall, even when `rainfall` above is a forecast
    # dict for the rainfall_7d/monthly_rainfall_anomaly factor slots.
    current_rainfall = await _rainfall_factors(db, aoi.id)
    freeze_thaw_depth_m = await _freeze_thaw_depth_m(
        db, aoi, lat, lon,
        {"rainfall_7d": current_rainfall["rainfall_7d"][0], "monthly_rainfall_anomaly": current_rainfall["monthly_rainfall_anomaly"][0]},
        soil_moisture[0],
    )
    slope_stability_factor = await _slope_stability_factor(
        db, aoi, terrain["slope"][0], freeze_thaw_depth_m[0], soil_moisture[0],
    )

    real_values = {
        **terrain,
        **rainfall,
        "soil_moisture": soil_moisture,
        "vegetation_loss": await _latest_raster_metric(db, aoi.id, "ndvi_change", "mean_ndvi_change"),
        "bare_soil_index": await _latest_raster_metric(db, aoi.id, "bsi", "mean_bsi"),
        **hydrology,
        "insar_deformation": await _insar_deformation_mm(db, aoi.id),
        "freeze_thaw_frequency": freeze_thaw_depth_m,
        "slope_stability_factor": slope_stability_factor,
        "deforestation_history": await _deforestation_history(db, aoi.id),
        "lithology_susceptibility": await _lithology_susceptibility(db, aoi.id),
        # Live rolling aggregate / static reference layers -- no single as_of
        # instant applies (see FactorInput.as_of docstring).
        "seismic_activity": (seismic_activity, None),
        "distance_to_fault_km": (distance_to_fault_km, None),
        "road_proximity_km": (distance_to_road_km, None),
        "historical_landslide_density": (historical_landslide_density, None),
    }

    factors = []
    for name, (raw_value, as_of) in real_values.items():
        t = thresholds[name]
        factors.append(
            FactorInput(
                name=name, available=raw_value is not None, raw_value=raw_value,
                weight=weights[name], data_source="computed", low=t["low"], high=t["high"],
                as_of=as_of,
            )
        )
    for name in STUB_BACKED_FACTORS:
        t = thresholds[name]
        factors.append(
            FactorInput(
                name=name, available=False, raw_value=None, weight=weights[name],
                data_source="pending_geology_layer_M5", low=t["low"], high=t["high"],
                notes="Awaiting a real lithology/fault data source -- see docs M5.",
            )
        )
    return factors


def _shadow_gb_score(factors: list[FactorInput]) -> float | None:
    """Reuses the same factor values `gather_factors()` already fetched for
    the primary L2 score (via `FactorInput.raw_value`/`available`) -- no
    second round of DB/raster/API calls. Returns None (not a fabricated
    fallback) whenever the shadow model isn't available yet (artifact not
    built), or the segment doesn't have enough real factor coverage for a
    trustworthy call (see `shadow_model.MIN_AVAILABLE_FRACTION`) -- a real,
    disclosed absence, same posture as every other unavailable factor in
    this engine, not a reason to fail the primary assessment."""
    real_values = {f.name: (f.raw_value if f.available else None, f.as_of) for f in factors}
    try:
        result = compute_shadow_score(real_values)
    except Exception:  # noqa: BLE001 -- shadow score is a secondary, experimental signal; its failure must never block the primary L2 assessment
        return None
    return result.score


async def recalc_landslide_hazard(db: AsyncSession, aoi: AOI) -> RiskAssessment:
    factors = await gather_factors(db, aoi)
    result = compute_risk_score(factors, aoi.config_snapshot["landslide_hazard_level_cutoffs"])
    shadow_gb_score = _shadow_gb_score(factors)

    now = datetime.now(timezone.utc)
    assessment = RiskAssessment(
        aoi_id=aoi.id, assessed_at=now, overall_score=result.overall_score,
        risk_level=result.risk_level, confidence_pct=result.confidence_pct,
        method_version=PLUGIN_VERSION, created_at=now, shadow_gb_score=shadow_gb_score,
        kind="nowcast",
    )
    db.add(assessment)
    await db.flush()

    for c in result.contributions:
        db.add(
            RiskFactorContribution(
                risk_assessment_id=assessment.id, factor_name=c.name, available=c.available,
                raw_value=c.raw_value, normalized_score=c.normalized_score, weight=c.weight,
                weighted_contribution=c.weighted_contribution, data_source=c.data_source, notes=c.notes,
                as_of=c.as_of,
            )
        )

    previous = (
        await db.execute(
            select(RiskAssessment)
            .where(
                RiskAssessment.aoi_id == aoi.id, RiskAssessment.id != assessment.id,
                RiskAssessment.kind == "nowcast",
            )
            .order_by(RiskAssessment.assessed_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()

    await db.commit()
    await db.refresh(assessment)

    await publish_event(
        db, EventType.RISK_LANDSLIDE_RECALCULATED,
        EventPayload(
            aoi_id=aoi.id,
            data={
                "risk_assessment_id": str(assessment.id),
                "overall_score": assessment.overall_score,
                "risk_level": assessment.risk_level,
                "confidence_pct": assessment.confidence_pct,
            },
        ),
    )

    if previous is None or previous.risk_level != assessment.risk_level:
        alert = Alert(
            aoi_id=aoi.id, risk_assessment_id=assessment.id, level=assessment.risk_level,
            message=(
                f"Landslide hazard level changed to '{assessment.risk_level}' "
                f"(score {assessment.overall_score:.1f}/100, {assessment.confidence_pct:.0f}% confidence)"
            ),
            triggered_at=now,
        )
        db.add(alert)
        await db.commit()
        await db.refresh(alert)

        await publish_event(
            db, EventType.RISK_LANDSLIDE_THRESHOLD_CROSSED,
            EventPayload(
                aoi_id=aoi.id,
                data={
                    "alert_id": str(alert.id),
                    "risk_level": assessment.risk_level,
                    "overall_score": assessment.overall_score,
                    "message": alert.message,
                },
            ),
        )

    return assessment


async def recalc_landslide_hazard_forecast(
    db: AsyncSession, aoi: AOI, horizon_hours: int = FORECAST_HORIZON_HOURS,
) -> RiskAssessment:
    """Forecast counterpart to `recalc_landslide_hazard`: identical scoring
    path (same `compute_risk_score`, same calibrated weights/thresholds),
    but run on `gather_factors_forecast()`'s projected rainfall instead of
    observed -- see that function's docstring for exactly what is and isn't
    projected. Persisted as its own `RiskAssessment` row (`kind="forecast"`,
    `horizon_hours` set) rather than overwriting or mixing into the nowcast
    history, so the `previous` lookup below only ever compares this forecast
    against the prior *forecast* -- a threshold crossing here means "the
    projection for ~`horizon_hours` ahead changed", not "today's live
    conditions changed" (that's still `RISK_LANDSLIDE_THRESHOLD_CROSSED`,
    raised by `recalc_landslide_hazard`).

    `shadow_gb_score` is left None here: the shadow Gradient Boosting model
    was only ever validated against live, fully-observed factor coverage
    (see shadow_model.py), not a set with two factors substituted for a
    forecast projection -- calling it here would be a real second opinion
    on data it was never evaluated against."""
    factors = await gather_factors_forecast(db, aoi, horizon_hours)
    result = compute_risk_score(factors, aoi.config_snapshot["landslide_hazard_level_cutoffs"])

    now = datetime.now(timezone.utc)
    assessment = RiskAssessment(
        aoi_id=aoi.id, assessed_at=now, overall_score=result.overall_score,
        risk_level=result.risk_level, confidence_pct=result.confidence_pct,
        method_version=PLUGIN_VERSION, created_at=now, shadow_gb_score=None,
        kind="forecast", horizon_hours=horizon_hours,
    )
    db.add(assessment)
    await db.flush()

    for c in result.contributions:
        db.add(
            RiskFactorContribution(
                risk_assessment_id=assessment.id, factor_name=c.name, available=c.available,
                raw_value=c.raw_value, normalized_score=c.normalized_score, weight=c.weight,
                weighted_contribution=c.weighted_contribution, data_source=c.data_source, notes=c.notes,
                as_of=c.as_of,
            )
        )

    previous = (
        await db.execute(
            select(RiskAssessment)
            .where(
                RiskAssessment.aoi_id == aoi.id, RiskAssessment.id != assessment.id,
                RiskAssessment.kind == "forecast",
            )
            .order_by(RiskAssessment.assessed_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()

    await db.commit()
    await db.refresh(assessment)

    await publish_event(
        db, EventType.RISK_LANDSLIDE_FORECAST_RECALCULATED,
        EventPayload(
            aoi_id=aoi.id,
            data={
                "risk_assessment_id": str(assessment.id),
                "overall_score": assessment.overall_score,
                "risk_level": assessment.risk_level,
                "confidence_pct": assessment.confidence_pct,
                "horizon_hours": horizon_hours,
            },
        ),
    )

    if previous is None or previous.risk_level != assessment.risk_level:
        lead_time_days = horizon_hours / 24.0
        alert = Alert(
            aoi_id=aoi.id, risk_assessment_id=assessment.id, level=assessment.risk_level,
            message=(
                f"Landslide hazard forecast ({lead_time_days:.0f}-day lead time) now projects level "
                f"'{assessment.risk_level}' (score {assessment.overall_score:.1f}/100, "
                f"{assessment.confidence_pct:.0f}% confidence)"
            ),
            triggered_at=now,
        )
        db.add(alert)
        await db.commit()
        await db.refresh(alert)

        await publish_event(
            db, EventType.RISK_LANDSLIDE_FORECAST_THRESHOLD_CROSSED,
            EventPayload(
                aoi_id=aoi.id,
                data={
                    "alert_id": str(alert.id),
                    "risk_level": assessment.risk_level,
                    "overall_score": assessment.overall_score,
                    "message": alert.message,
                    "horizon_hours": horizon_hours,
                    "lead_time_hours": horizon_hours,
                },
            ),
        )

    return assessment


async def _handle_recalc(aoi_id: str) -> None:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aoi = (await db.execute(select(AOI).where(AOI.id == aoi_id))).scalar_one()
        if not _is_corridor_segment(aoi):
            return
        await recalc_landslide_hazard(db, aoi)


async def _handle_recalc_forecast(aoi_id: str) -> None:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aoi = (await db.execute(select(AOI).where(AOI.id == aoi_id))).scalar_one()
        if not _is_corridor_segment(aoi):
            return
        await recalc_landslide_hazard_forecast(db, aoi)


async def recalc_landslide_hazard_for_all_active_corridor_segments() -> dict[str, dict]:
    sessionmaker = get_sessionmaker()
    results: dict[str, dict] = {}
    async with sessionmaker() as db:
        aois = (await db.execute(select(AOI).where(AOI.active.is_(True)))).scalars().all()
        for aoi in aois:
            if not _is_corridor_segment(aoi):
                continue
            assessment = await recalc_landslide_hazard(db, aoi)
            results[aoi.code] = {
                "overall_score": assessment.overall_score,
                "risk_level": assessment.risk_level,
                "confidence_pct": assessment.confidence_pct,
            }
    return results


async def recalc_landslide_hazard_forecast_for_all_active_corridor_segments() -> dict[str, dict]:
    """Entry point for the admin run-now endpoint -- like the nowcast
    version, but also driven automatically by `WEATHER_FORECAST_INGESTED`
    (see `handle_landslide_hazard_forecast_trigger` below) each time
    Open-Meteo's ingestion cycle brings in fresh forecast rows."""
    sessionmaker = get_sessionmaker()
    results: dict[str, dict] = {}
    async with sessionmaker() as db:
        aois = (await db.execute(select(AOI).where(AOI.active.is_(True)))).scalars().all()
        for aoi in aois:
            if not _is_corridor_segment(aoi):
                continue
            assessment = await recalc_landslide_hazard_forecast(db, aoi)
            results[aoi.code] = {
                "overall_score": assessment.overall_score,
                "risk_level": assessment.risk_level,
                "confidence_pct": assessment.confidence_pct,
                "horizon_hours": assessment.horizon_hours,
            }
    return results


@on_event(
    EventType.SEGMENT_TERRAIN_COMPLETED,
    EventType.METRICS_RAINFALL_RECALCULATED,
    EventType.WEATHER_OBSERVATION_INGESTED,
    EventType.SEISMIC_EVENT_DETECTED,
    EventType.RASTER_VEGETATION_CHANGE_COMPLETED,
    EventType.RASTER_BARE_SOIL_INDEX_COMPLETED,
)
async def handle_landslide_hazard_trigger(ctx, event_id: str, aoi_id: str | None, occurred_at: str, data: dict) -> None:
    if aoi_id is None:
        return
    await _handle_recalc(aoi_id)


@on_event(EventType.WEATHER_FORECAST_INGESTED)
async def handle_landslide_hazard_forecast_trigger(
    ctx, event_id: str, aoi_id: str | None, occurred_at: str, data: dict
) -> None:
    """Recomputes the forecast assessment whenever Open-Meteo brings in new
    forecast rows for this AOI -- the forecast projection is otherwise stale
    the moment a new forecast is issued (unlike the nowcast path, which is
    also triggered by several other live-data events, forecast has exactly
    one real driver)."""
    if aoi_id is None:
        return
    await _handle_recalc_forecast(aoi_id)
