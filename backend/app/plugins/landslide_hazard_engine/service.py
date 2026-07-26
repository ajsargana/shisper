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
from app.db.models.weather import WeatherForecast, WeatherObservation
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.registry import on_event
from app.events.types import EventPayload, EventType
from app.plugins.glof_risk_engine.core import FactorInput, compute_risk_score
from app.plugins.landslide_hazard_engine.relative_trigger import (
    GRADE_RULES,
    NO_TRIGGER,
    TriggerResult,
    evaluate,
)

# How far back the persistence/dwell rules may look for real prior cycles. The
# longest rule is WATCH's 3-day dwell; 14 days leaves room for a slow poll
# cadence without dragging in stale cycles that should have expired.
MAX_TRIGGER_LOOKBACK_DAYS = 14
from app.plugins.landslide_hazard_engine.shadow_model import compute_shadow_score
from app.plugins.landslide_hazard_engine.snowmelt import SnowSample, SnowmeltResult, compute_snowmelt
from app.plugins.landslide_hazard_engine.thaw_depth import historical_slope_stability_factor, historical_thaw_depth
from app.plugins.rainfall_analysis.service import FORECAST_HORIZON_HOURS, compute_rainfall_forecast_metrics

PLUGIN_NAME = "landslide_hazard_engine"
PLUGIN_VERSION = "0.1.0"

# Multi-horizon forecast fan. A single 168h (7-day) projection resolves no
# lead time -- a storm arriving in 48h and one arriving in 6 days land in the
# same number. Each cycle we run the same forecast scoring at each horizon and
# persist one RiskAssessment per horizon (kind="forecast", horizon_hours set),
# so an operator sees *when* the projected hazard rises, not just that it does.
# 168 stays in the set as the long-range anchor (and preserves continuity with
# the prior single-horizon behaviour, `FORECAST_HORIZON_HOURS`). Ordered
# shortest-first so the most decision-relevant lead times compute first.
FORECAST_HORIZONS: tuple[int, ...] = (24, 48, 72, FORECAST_HORIZON_HOURS)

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
    reads (rainfall_7d, monthly_rainfall_anomaly) with a rolling 7-day
    accumulation ENDING `horizon_hours` ahead -- observed antecedent rain for
    the past portion of that window plus Open-Meteo forecast rain for the
    future portion (see `compute_rainfall_forecast_metrics`). Slotted into the
    identical `rainfall_7d`/`monthly_rainfall_anomaly` factor names so the
    live-calibrated weight and low/high normalization bounds for those two
    factors apply unchanged to the projected values -- which is exactly why
    the window is a full 7 days at every horizon rather than a future-only
    span that would under-read against 7-day-calibrated bounds."""
    forecast = await compute_rainfall_forecast_metrics(db, aoi, horizon_hours)
    if forecast is None:
        return {"rainfall_7d": (None, None), "monthly_rainfall_anomaly": (None, None)}
    as_of = forecast["forecast_issued_at"]
    return {
        "rainfall_7d": (forecast["rainfall_forecast_mm"], as_of),
        "monthly_rainfall_anomaly": (forecast["projected_monthly_anomaly_pct"], as_of),
    }


_SOIL_MOISTURE_FORECAST_LAYERS = ("soil_moisture_0_to_1cm", "soil_moisture_1_to_3cm", "soil_moisture_3_to_9cm")


def _forecast_soil_moisture_peak(raw_rows) -> float | None:
    """Reduce the per-hour forecast rows to the single saturation value the
    `soil_moisture` factor should carry -- the horizon *peak*, not the mean.

    Each hour's value is the mean of `_SOIL_MOISTURE_FORECAST_LAYERS` (the
    three shallowest layers Open-Meteo exposes, 0-1/1-3/3-9cm, blended to
    approximate SMAP's ~0-5cm sensing depth -- the depth `soil_moisture` is
    calibrated against). Across the horizon we take the peak of those hourly
    means because a slide triggers at the *wettest* the ground gets in the
    window, not its average: a sharp day-3 storm that saturates the soil and
    then drains would be washed out by a horizon mean, hiding exactly the
    condition the forecast exists to warn about. Soil moisture is a
    slow-varying state variable (hourly, drained volumetric water content),
    so this peak is a sustained saturation level, not an instantaneous
    precipitation spike -- no percentile smoothing needed.

    Returns None -- not a fabricated fallback -- when no row carries the
    layers (e.g. rows ingested before these layers were wired into
    HOURLY_VARS); the caller falls back to the real current reading."""
    peak = None
    for raw in raw_rows:
        layer_values = [raw.get(k) for k in _SOIL_MOISTURE_FORECAST_LAYERS if raw.get(k) is not None]
        if layer_values:
            hourly_mean = sum(layer_values) / len(layer_values)
            if peak is None or hourly_mean > peak:
                peak = hourly_mean
    return peak


async def _soil_moisture_forecast(db: AsyncSession, aoi: AOI, horizon_hours: int) -> tuple[float | None, datetime | None]:
    """Real Open-Meteo forecast soil moisture reduced to the horizon *peak*
    saturation (see `_forecast_soil_moisture_peak` for why peak, not mean,
    and for the layer blend). These layers ride along in WeatherForecast.raw
    (open_meteo.py's HOURLY_VARS), not a dedicated column, since nothing
    consumed them before this.

    Returns (None, None) -- not a fabricated fallback -- when no forecast
    has been ingested yet, or the ingested rows predate this factor being
    wired up (raw lacks the keys); the caller falls back to the real current
    SMAP/ERA5 reading via `_soil_moisture`, the nearest real number
    available, same posture as every other forecast substitution here."""
    now = datetime.now(timezone.utc)
    horizon_end = now + timedelta(hours=horizon_hours)
    latest_issue = (
        await db.execute(
            select(func.max(WeatherForecast.forecast_issued_at)).where(
                WeatherForecast.aoi_id == aoi.id, WeatherForecast.source == "open_meteo",
            )
        )
    ).scalar_one_or_none()
    if latest_issue is None:
        return None, None

    rows = (
        await db.execute(
            select(WeatherForecast.raw).where(
                WeatherForecast.aoi_id == aoi.id, WeatherForecast.source == "open_meteo",
                WeatherForecast.forecast_issued_at == latest_issue,
                WeatherForecast.valid_at > now, WeatherForecast.valid_at <= horizon_end,
            )
        )
    ).scalars().all()

    peak = _forecast_soil_moisture_peak(rows)
    if peak is None:
        return None, None
    return peak, latest_issue


async def _forecast_daily_mean_temperature_c(
    db: AsyncSession, aoi: AOI, now: datetime, horizon_end: datetime,
) -> dict:
    """Real Open-Meteo forecast temperature (already ingested for the
    rainfall/soil-moisture forecast paths), reduced to a {date: mean_c} map
    -- the exact shape `historical_thaw_depth`'s `forecast_daily_mean_c`
    fallback needs to fill in the future days its ERA5 reanalysis window
    can't reach."""
    latest_issue = (
        await db.execute(
            select(func.max(WeatherForecast.forecast_issued_at)).where(
                WeatherForecast.aoi_id == aoi.id, WeatherForecast.source == "open_meteo",
            )
        )
    ).scalar_one_or_none()
    if latest_issue is None:
        return {}

    rows = (
        await db.execute(
            select(WeatherForecast.valid_at, WeatherForecast.temperature_c).where(
                WeatherForecast.aoi_id == aoi.id, WeatherForecast.source == "open_meteo",
                WeatherForecast.forecast_issued_at == latest_issue,
                WeatherForecast.valid_at > now, WeatherForecast.valid_at <= horizon_end,
                WeatherForecast.temperature_c.isnot(None),
            )
        )
    ).all()

    by_day: dict = {}
    for valid_at, temp_c in rows:
        by_day.setdefault(valid_at.date(), []).append(temp_c)
    return {day: sum(vals) / len(vals) for day, vals in by_day.items()}


async def _freeze_thaw_depth_m_forecast(
    db: AsyncSession, aoi: AOI, lat: float, lon: float, horizon_hours: int,
    rainfall: dict[str, float | None], real_soil_moisture: float | None,
) -> tuple[float | None, datetime | None]:
    """Forecast counterpart to `_freeze_thaw_depth_m`: same Stefan-equation
    active-layer thaw-depth model (`historical_thaw_depth`), but the trailing
    90-day thawing-index window is evaluated as of the forecast horizon
    instead of "now" -- days between now and the horizon (which ERA5
    reanalysis has no values for) are filled from Open-Meteo's own forecast
    temperature instead of being silently dropped, so the returned depth
    reflects the actual forecast trajectory rather than today's snapshot
    repeated forward."""
    now = datetime.now(timezone.utc)
    horizon_end = now + timedelta(hours=horizon_hours)
    forecast_daily_mean_c = await _forecast_daily_mean_temperature_c(db, aoi, now, horizon_end)
    depth_m, _source, _proxy_index = await historical_thaw_depth(
        db, aoi, lat, lon, horizon_end, rainfall, real_soil_moisture,
        forecast_daily_mean_c=forecast_daily_mean_c,
    )
    return depth_m, None


# Observed lead-in pulled before "now" when assembling the snowmelt series:
# long enough for real antecedent snowfall to build the pack that forecast
# rain later melts, and it matches Open-Meteo's own 7-day observation
# retention (open_meteo.py's past_days=7), so no reach beyond stored data.
_SNOWMELT_LEADIN_HOURS = 168


async def _segment_elevation_m(db: AsyncSession, aoi_id) -> float | None:
    """Segment mean elevation from the latest terrain analysis (real DEM,
    8 m HMA where available -- see segment_terrain_analysis). None -- not a
    fabricated default -- when terrain hasn't been computed yet or predates
    the `mean_elevation_m` column; the snowmelt signal is then skipped rather
    than run at a made-up elevation."""
    terrain = await _latest(db, TerrainMetric, aoi_id, TerrainMetric.computed_at)
    return terrain.mean_elevation_m if terrain is not None else None


def _freezing_level_from_raw(raw: dict | None) -> float | None:
    return raw.get("freezing_level_height") if raw else None


async def _rain_on_snow_forecast(
    db: AsyncSession, aoi: AOI, elevation_m: float, horizon_hours: int,
) -> SnowmeltResult | None:
    """Assemble one continuous hourly precip + freezing-level series -- recent
    observed hours (the antecedent-snowpack lead-in) followed by the latest
    forecast issue out to the horizon -- and run the snowmelt / rain-on-snow
    model (`compute_snowmelt`) on it at the true segment elevation, reporting
    the peak forcing over the forward (forecast) window only.

    Both tables carry precipitation as a real column and the freezing level in
    `raw` (open_meteo.py's EXTRA_RAW_VARS). Returns None -- not a fabricated
    zero -- when no forecast has been ingested or none of the rows carry a
    freezing level (rows predating that variable being captured); the caller
    then simply leaves `rain_on_snow_score` unset."""
    now = datetime.now(timezone.utc)
    leadin_start = now - timedelta(hours=_SNOWMELT_LEADIN_HOURS)
    horizon_end = now + timedelta(hours=horizon_hours)

    latest_issue = (
        await db.execute(
            select(func.max(WeatherForecast.forecast_issued_at)).where(
                WeatherForecast.aoi_id == aoi.id, WeatherForecast.source == "open_meteo",
            )
        )
    ).scalar_one_or_none()
    if latest_issue is None:
        return None

    obs_rows = (
        await db.execute(
            select(WeatherObservation.observed_at, WeatherObservation.precipitation_mm, WeatherObservation.raw)
            .where(
                WeatherObservation.aoi_id == aoi.id, WeatherObservation.source == "open_meteo",
                WeatherObservation.observed_at > leadin_start, WeatherObservation.observed_at <= now,
            )
        )
    ).all()
    fc_rows = (
        await db.execute(
            select(WeatherForecast.valid_at, WeatherForecast.precipitation_mm, WeatherForecast.raw)
            .where(
                WeatherForecast.aoi_id == aoi.id, WeatherForecast.source == "open_meteo",
                WeatherForecast.forecast_issued_at == latest_issue,
                WeatherForecast.valid_at > now, WeatherForecast.valid_at <= horizon_end,
            )
        )
    ).all()

    samples = [
        SnowSample(valid_at=ts, precipitation_mm=precip, freezing_level_m=_freezing_level_from_raw(raw))
        for ts, precip, raw in [*obs_rows, *fc_rows]
    ]
    samples.sort(key=lambda s: s.valid_at)
    if not any(s.freezing_level_m is not None for s in samples):
        return None

    result = compute_snowmelt(samples, elevation_m=elevation_m, forecast_from=now)
    return result if result.rain_on_snow_score is not None else None


async def _rain_on_snow_nowcast(
    db: AsyncSession, aoi: AOI, elevation_m: float,
) -> SnowmeltResult | None:
    """Nowcast counterpart to `_rain_on_snow_forecast`: the same snowmelt /
    rain-on-snow model run over the trailing *observed* window only (recent
    WeatherObservation rows), reporting the peak antecedent forcing that bears
    on today's hazard.

    The window is `_SNOWMELT_LEADIN_HOURS` of observations -- Open-Meteo's own
    retention (past_days=7), so no reach beyond stored data. That is shorter
    than the 30-day window the historical calibration feature used
    (add_rain_on_snow_feature.py), so live nowcast values run conservative
    relative to the calibrated scale -- a disclosed window mismatch, not a
    fabricated value, and the nearest real data the live store holds. Returns
    None when no observation carries a freezing level."""
    now = datetime.now(timezone.utc)
    leadin_start = now - timedelta(hours=_SNOWMELT_LEADIN_HOURS)
    obs_rows = (
        await db.execute(
            select(WeatherObservation.observed_at, WeatherObservation.precipitation_mm, WeatherObservation.raw)
            .where(
                WeatherObservation.aoi_id == aoi.id, WeatherObservation.source == "open_meteo",
                WeatherObservation.observed_at > leadin_start, WeatherObservation.observed_at <= now,
            )
        )
    ).all()
    samples = [
        SnowSample(valid_at=ts, precipitation_mm=precip, freezing_level_m=_freezing_level_from_raw(raw))
        for ts, precip, raw in obs_rows
    ]
    samples.sort(key=lambda s: s.valid_at)
    if not any(s.freezing_level_m is not None for s in samples):
        return None
    result = compute_snowmelt(samples, elevation_m=elevation_m)
    return result if result.rain_on_snow_score is not None else None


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
    substituted with a rolling 7-day accumulation ending `horizon_hours`
    ahead -- real observed antecedent rain for the elapsed part of that
    window plus Open-Meteo forecast rain for the part still ahead (see
    `_rainfall_factors_forecast`), rather than observed-only.

    Three more ride the same forecast horizon as of 2026-07-22: soil_moisture
    (Open-Meteo's own forecast soil moisture, `_soil_moisture_forecast`),
    freeze_thaw_frequency (the Stefan-equation model's 90-day antecedent
    window evaluated as of the horizon date, with the future days ERA5
    reanalysis can't reach filled from Open-Meteo forecast temperature --
    `_freeze_thaw_depth_m_forecast`), and slope_stability_factor (a pure
    function of that depth + the segment's own static slope, so it inherits
    the projection for free). That's 5 of 21 factors now genuinely
    forecast-driven; each falls back to its real current value when its own
    forecast source is unavailable (nearest real number, never fabricated).

    The remaining 16 -- terrain, satellite-derived vegetation/bare-soil/InSAR
    change, lithology, historical density, seismic activity, static
    distances, etc. -- have NO real predictive data source wired up anywhere
    in this system (no vegetation-change forecast product exists, earthquakes
    aren't predictable, terrain doesn't move on a 7-day horizon) and are
    carried forward at their current live value, same posture as a static
    reference layer, rather than invented. This is a real v1 boundary,
    disclosed here rather than hidden: the resulting score answers "what
    would the hazard score look like if the forecast rainfall/soil-moisture/
    thaw trajectory materializes," using the current value for everything
    this system has no way to project."""
    rainfall = await _rainfall_factors_forecast(db, aoi, horizon_hours)
    return await _gather_factors_impl(db, aoi, rainfall, forecast_horizon_hours=horizon_hours)


async def _gather_factors_impl(
    db: AsyncSession, aoi: AOI, rainfall: dict[str, tuple[float | None, datetime | None]],
    forecast_horizon_hours: int | None = None,
) -> list[FactorInput]:
    # rain_on_snow_score defaults keep this safe to run against a corridor
    # config that predates the factor being calibrated in (weight 0.0 -> it's
    # recorded as a contribution but doesn't move the score until the config
    # carries a real weight); a config that DOES define it overrides both.
    thresholds = {"rain_on_snow_score": {"low": 0, "high": 100}, **aoi.config_snapshot["landslide_hazard_thresholds"]}
    weights = {"rain_on_snow_score": 0.0, **aoi.config_snapshot["landslide_hazard_weights"]}

    terrain = await _terrain_factors(db, aoi.id)
    hydrology = await _hydrology_factors(db, aoi.id)
    seismic_activity = await _seismic_activity_score(db, aoi.id)
    distance_to_fault_km = await _distance_to_nearest_fault_km(db, aoi)
    distance_to_road_km = await _distance_to_nearest_road_km(db, aoi)
    historical_landslide_density = await _historical_landslide_density(db, aoi.id)

    lat, lon = aoi_representative_point(aoi)

    if forecast_horizon_hours is None:
        soil_moisture = await _soil_moisture(db, aoi.id)
        current_rainfall = await _rainfall_factors(db, aoi.id)
        freeze_thaw_depth_m = await _freeze_thaw_depth_m(
            db, aoi, lat, lon,
            {"rainfall_7d": current_rainfall["rainfall_7d"][0], "monthly_rainfall_anomaly": current_rainfall["monthly_rainfall_anomaly"][0]},
            soil_moisture[0],
        )
    else:
        # Forecast path: soil_moisture and freeze_thaw_frequency are
        # genuinely projected (see gather_factors_forecast's docstring),
        # each falling back to the real current reading -- via `or` on the
        # tuple, not a fabricated value -- if its own forecast source is
        # unavailable.
        soil_moisture = await _soil_moisture_forecast(db, aoi, forecast_horizon_hours)
        if soil_moisture[0] is None:
            soil_moisture = await _soil_moisture(db, aoi.id)
        freeze_thaw_depth_m = await _freeze_thaw_depth_m_forecast(
            db, aoi, lat, lon, forecast_horizon_hours,
            {"rainfall_7d": rainfall["rainfall_7d"][0], "monthly_rainfall_anomaly": rainfall["monthly_rainfall_anomaly"][0]},
            soil_moisture[0],
        )
        if freeze_thaw_depth_m[0] is None:
            current_rainfall = await _rainfall_factors(db, aoi.id)
            freeze_thaw_depth_m = await _freeze_thaw_depth_m(
                db, aoi, lat, lon,
                {"rainfall_7d": current_rainfall["rainfall_7d"][0], "monthly_rainfall_anomaly": current_rainfall["monthly_rainfall_anomaly"][0]},
                soil_moisture[0],
            )

    slope_stability_factor = await _slope_stability_factor(
        db, aoi, terrain["slope"][0], freeze_thaw_depth_m[0], soil_moisture[0],
    )

    # Real snowmelt / rain-on-snow forcing at the true segment elevation
    # (snowmelt.py) -- nowcast from the trailing observed window, forecast
    # from the observed lead-in + forecast trajectory. Now a genuine weighted
    # factor (calibrated L2 weight, run kkh172patch4+ROS), not just the
    # parallel `rain_on_snow_score` column. None -- factor unavailable, not a
    # fabricated 0 -- when the segment has no DEM elevation yet or no
    # freezing-level data has been ingested.
    rain_on_snow: tuple[float | None, datetime | None] = (None, None)
    elevation_m = await _segment_elevation_m(db, aoi.id)
    if elevation_m is not None:
        if forecast_horizon_hours is None:
            snowmelt_result = await _rain_on_snow_nowcast(db, aoi, elevation_m)
        else:
            snowmelt_result = await _rain_on_snow_forecast(db, aoi, elevation_m, forecast_horizon_hours)
        if snowmelt_result is not None:
            rain_on_snow = (snowmelt_result.rain_on_snow_score, None)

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
        "rain_on_snow_score": rain_on_snow,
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


async def _relative_trigger(db: AsyncSession, aoi: AOI, factors: list[FactorInput], now: datetime) -> TriggerResult:
    """Grade this segment's rainfall against its OWN 21-year record.

    Reuses the `rainfall_7d` value `gather_factors` already fetched -- no second
    round of calls. Persistence and dwell need real past cycles, so those come
    from this segment's stored assessment history; a segment with no history
    simply cannot arm a persistence-2 grade yet, which is correct rather than
    something to paper over."""
    cuts = (aoi.config_snapshot or {}).get("landslide_relative_trigger", {}).get("rain7d_cuts_mm")
    rain_7d = next((f.raw_value for f in factors if f.name == "rainfall_7d" and f.available), None)
    if rain_7d is None or not cuts:
        return TriggerResult(NO_TRIGGER, None, "no rainfall reading or no segment climatology")

    lookback = now - timedelta(days=MAX_TRIGGER_LOOKBACK_DAYS)
    prior = (
        await db.execute(
            select(RiskAssessment.assessed_at, RiskAssessment.trigger_rain7d_pct)
            .where(
                RiskAssessment.aoi_id == aoi.id,
                RiskAssessment.kind == "nowcast",
                RiskAssessment.assessed_at >= lookback,
                RiskAssessment.trigger_rain7d_pct.is_not(None),
            )
            .order_by(RiskAssessment.assessed_at.desc())
        )
    ).all()
    recent_qualifying = {
        grade: [t for t, pct in prior if pct is not None and pct >= threshold]
        for grade, threshold, _, _ in GRADE_RULES
    }
    return evaluate(rain_7d, cuts, recent_qualifying, now)


async def recalc_landslide_hazard(db: AsyncSession, aoi: AOI) -> RiskAssessment:
    factors = await gather_factors(db, aoi)
    result = compute_risk_score(factors, aoi.config_snapshot["landslide_hazard_level_cutoffs"])
    shadow_gb_score = _shadow_gb_score(factors)

    now = datetime.now(timezone.utc)
    trigger = await _relative_trigger(db, aoi, factors, now)

    assessment = RiskAssessment(
        aoi_id=aoi.id, assessed_at=now, overall_score=result.overall_score,
        risk_level=result.risk_level, confidence_pct=result.confidence_pct,
        method_version=PLUGIN_VERSION, created_at=now, shadow_gb_score=shadow_gb_score,
        kind="nowcast",
        trigger_grade=trigger.grade, trigger_rain7d_pct=trigger.rain7d_pct,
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
    on data it was never evaluated against.

    `rain_on_snow_score` is now a real weighted factor (calibrated L2 weight,
    computed inside `gather_factors_forecast`); the column here is sourced
    directly from that factor's raw value rather than recomputed, so the
    stored signal and the scored contribution can never disagree. None when
    the segment has no elevation yet or no freezing-level data has been
    ingested -- a disclosed absence, not a fabricated zero."""
    factors = await gather_factors_forecast(db, aoi, horizon_hours)
    result = compute_risk_score(factors, aoi.config_snapshot["landslide_hazard_level_cutoffs"])

    ros_factor = next((f for f in factors if f.name == "rain_on_snow_score" and f.available), None)
    rain_on_snow_score = ros_factor.raw_value if ros_factor is not None else None

    now = datetime.now(timezone.utc)
    assessment = RiskAssessment(
        aoi_id=aoi.id, assessed_at=now, overall_score=result.overall_score,
        risk_level=result.risk_level, confidence_pct=result.confidence_pct,
        method_version=PLUGIN_VERSION, created_at=now, shadow_gb_score=None,
        kind="forecast", horizon_hours=horizon_hours, rain_on_snow_score=rain_on_snow_score,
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

    # Compare only against the prior forecast at the SAME horizon. With the
    # multi-horizon fan (`FORECAST_HORIZONS`) several forecast rows are
    # written per AOI per cycle; without the horizon_hours filter the
    # "previous" lookup would grab whichever horizon was written last and
    # fire a threshold-crossing alert every time the 24h and 168h
    # projections happened to disagree -- a level change here must mean "the
    # N-hour projection itself changed", not "a different horizon ran".
    previous = (
        await db.execute(
            select(RiskAssessment)
            .where(
                RiskAssessment.aoi_id == aoi.id, RiskAssessment.id != assessment.id,
                RiskAssessment.kind == "forecast",
                RiskAssessment.horizon_hours == horizon_hours,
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
        # Fan the whole horizon set on every forecast-ingest so all lead
        # times stay in step with the freshest Open-Meteo issue.
        for horizon_hours in FORECAST_HORIZONS:
            await recalc_landslide_hazard_forecast(db, aoi, horizon_hours=horizon_hours)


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


async def recalc_landslide_hazard_forecast_for_all_active_corridor_segments() -> dict[str, list[dict]]:
    """Entry point for the admin run-now endpoint -- like the nowcast
    version, but also driven automatically by `WEATHER_FORECAST_INGESTED`
    (see `handle_landslide_hazard_forecast_trigger` below) each time
    Open-Meteo's ingestion cycle brings in fresh forecast rows.

    Returns one entry per segment code, each a list of the per-horizon
    projections (`FORECAST_HORIZONS`) ordered shortest lead time first."""
    sessionmaker = get_sessionmaker()
    results: dict[str, list[dict]] = {}
    async with sessionmaker() as db:
        aois = (await db.execute(select(AOI).where(AOI.active.is_(True)))).scalars().all()
        for aoi in aois:
            if not _is_corridor_segment(aoi):
                continue
            per_horizon: list[dict] = []
            for horizon_hours in FORECAST_HORIZONS:
                assessment = await recalc_landslide_hazard_forecast(db, aoi, horizon_hours=horizon_hours)
                per_horizon.append({
                    "overall_score": assessment.overall_score,
                    "risk_level": assessment.risk_level,
                    "confidence_pct": assessment.confidence_pct,
                    "horizon_hours": assessment.horizon_hours,
                })
            results[aoi.code] = per_horizon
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
