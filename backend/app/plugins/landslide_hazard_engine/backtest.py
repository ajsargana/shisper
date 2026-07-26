"""Temporal resimulation backtest: for each real COOLR historical landslide
event already in the DB (`historical_landslide_events`), reconstructs the
hazard engine's factor inputs as they actually were around that event's real
date and re-runs the same scoring formula, to check whether the model would
genuinely have flagged that segment elevated/high before or during the real
event -- not whether today's snapshot happens to correlate with history.

Tier 1: the factors with real, free, arbitrary-historical-date access --
rainfall (Open-Meteo's historical Archive API, ERA5-Land-derived, real data
back to 1940, not the live pipeline's small forecast window), seismic
activity (USGS's own FDSN catalog, real historical range queries),
terrain/hydrology/fault-distance (effectively static on this timescale, real
values reused from today rather than refetched, disclosed via `data_source`
not silently assumed).

Tier 2: soil_moisture/vegetation_loss/bare_soil_index are real historical
reconstructions too -- SMAP (`_historical_soil_moisture`, reusing smap.py's
own date-parameterized day-search primitives) and Sentinel-2 STAC
(`_historical_ndvi_bsi_factors`, reusing sentinel_stac.py's search + the same
compute_ndvi/compute_bsi core math the live event-driven path uses), both
free/no-quota real data sources. insar_deformation stays real-but-partial:
`_historical_insar_deformation` looks up a completed HyP3 job if one has been
deliberately, boundedly backfilled for this event
(`backend/scripts/backfill_corridor_insar_history.py`) -- HyP3 is free but a
shared community resource, so submitting a job per event automatically here
was deliberately not done (see that script's docstring); `TIER2_DEFERRED_FACTORS`
tracks only this one remaining always-deferred case.

COOLR only records positive events (a landslide happened) -- there's no
confirmed "nothing happened here" dataset, so a real false-positive rate /
precision isn't computable from this data alone. Only recall on the known
positives is measured, and that's reported honestly, not inflated into a
full confusion matrix this data can't support."""

import asyncio
import calendar
import logging
import math
import multiprocessing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import numpy as np
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import aoi_representative_point
from app.core.raster_io import read_window, resample_to_match
from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.models.insar import InSARDeformationMetric, InSARJob
from app.ingestion.sentinel_stac import search_scenes
from app.ingestion.smap import LOOKBACK_DAYS as SMAP_LOOKBACK_DAYS
from app.ingestion.smap import _extract_from_open_day, _search_and_open_day
from app.ingestion.soilgrids import fetch_soilgrids_for_aoi
from app.ingestion.usgs_earthquake import _distance_km, fetch_earthquakes_window
from app.plugins.bare_soil_index.core import compute_bsi
from app.plugins.glof_risk_engine.core import FactorInput, compute_risk_score
from app.plugins.landslide_hazard_engine.thaw_depth import (
    DEFAULT_PROXY_SCALE,
    historical_era5_soil_moisture,
    historical_slope_stability_factor,
    historical_thaw_depth,
)
from app.plugins.landslide_hazard_engine.service import (
    _distance_to_nearest_fault_km,
    _hydrology_factors,
    _terrain_factors,
)
from app.plugins.rainfall_analysis.core import monthly_anomaly_pct
from app.plugins.rainfall_analysis.service import ensure_climatology
from app.plugins.vegetation_index.core import compute_ndvi

logger = logging.getLogger(__name__)

RAINFALL_LOOKBACK_DAYS = 35  # matches compute_rainfall_metrics's own window
SEISMIC_LOOKBACK_DAYS = 30  # matches the live _seismic_activity_score's window
SMAP_POINT_BBOX_DEG = 0.5  # matches smap.py's own shared_bbox buffer convention
NDVI_BSI_LOOKBACK_DAYS = 240  # generous enough to usually find a real "previous" scene despite cloud/revisit gaps
NDVI_BSI_FORWARD_DAYS = 5
POINT_BBOX_DEG = 0.02  # ~2km at this latitude -- a small window around the point, not the whole segment/AOI

# The one factor still real-but-partial: insar_deformation is only ever
# populated where a deliberate, bounded HyP3 backfill job already exists for
# that event (see this module's docstring) -- never submitted automatically here.
TIER2_DEFERRED_FACTORS = ("insar_deformation",)

# `_historical_thaw_depth` (this module's original name for it) moved to
# `thaw_depth.py` so `service.py`'s live scoring path could import it too
# without a circular dependency (this module already imports several live-
# factor helpers *from* `service.py`) -- kept as a plain alias here since
# every existing call site in this codebase (this module, feature_extraction.py,
# patch_landslide_training_rows.py) still refers to it by the old name.
_historical_thaw_depth = historical_thaw_depth


# `_historical_slope_stability_factor` (this module's original name for it)
# moved to `thaw_depth.py` for the same reason `_historical_thaw_depth` was
# -- kept as a plain alias here since every existing call site in this
# codebase (this module, feature_extraction.py, patch_landslide_training_rows.py)
# still refers to it by the old name.
_historical_slope_stability_factor = historical_slope_stability_factor


ARCHIVE_FETCH_ATTEMPTS = 3


async def _historical_daily_precip_mm(lat: float, lon: float, end_date: datetime) -> dict[str, float] | None:
    """Real daily precipitation for [end_date - RAINFALL_LOOKBACK_DAYS, end_date]
    from Open-Meteo's historical Archive API -- not the live hourly forecast
    endpoint the running pipeline uses, since that only covers a small window
    around "now". Returns {iso_date: precip_mm}, or None if the archive has
    no data for this window. A handful of real transient ConnectTimeout/
    ConnectError failures were observed live hitting this host repeatedly
    across ~100+ calls (one per climatology year per event) -- retried a
    few times rather than failing the whole backtest on one flaky connection,
    same "one item's failure doesn't abort the batch" resilience already used
    elsewhere in this codebase (soilgrids.py, era5.py)."""
    settings = get_settings()
    start_date = (end_date - timedelta(days=RAINFALL_LOOKBACK_DAYS)).date().isoformat()
    last_exc: Exception | None = None
    for attempt in range(ARCHIVE_FETCH_ATTEMPTS):
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.get(
                    settings.open_meteo_archive_url,
                    params={
                        "latitude": lat, "longitude": lon,
                        "start_date": start_date, "end_date": end_date.date().isoformat(),
                        "daily": "precipitation_sum", "timezone": "UTC",
                    },
                )
                resp.raise_for_status()
                data = resp.json()
            break
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
            last_exc = exc
            continue
    else:
        raise last_exc
    daily = data.get("daily", {})
    times, values = daily.get("time"), daily.get("precipitation_sum")
    if not times or not values:
        return None
    return {t: v for t, v in zip(times, values) if v is not None}


async def _historical_rainfall_factors(
    db: AsyncSession, aoi: AOI, lat: float, lon: float, event_date: datetime
) -> dict[str, float | None]:
    daily = await _historical_daily_precip_mm(lat, lon, event_date)
    if daily is None:
        return {"rainfall_7d": None, "monthly_rainfall_anomaly": None}

    event_day = event_date.date()
    by_date = {datetime.fromisoformat(t).date(): v for t, v in daily.items()}

    rainfall_7d = sum(v for d, v in by_date.items() if event_day - timedelta(days=7) < d <= event_day)
    month_start = event_day.replace(day=1)
    month_to_date = sum(v for d, v in by_date.items() if month_start <= d <= event_day)

    climatology = await ensure_climatology(db, aoi, event_date.month, lat, lon, anchor_date=event_date)
    anomaly_pct = None
    if climatology is not None:
        days_in_month = calendar.monthrange(event_date.year, event_date.month)[1]
        anomaly_pct = monthly_anomaly_pct(
            month_to_date, climatology.mean_monthly_precip_mm, event_date.day, days_in_month
        )

    return {"rainfall_7d": rainfall_7d, "monthly_rainfall_anomaly": anomaly_pct}


async def _historical_seismic_score(aoi: AOI, lat: float, lon: float, event_date: datetime) -> float | None:
    """Same real magnitude/distance/time-decay formula as the live
    `_seismic_activity_score`, sourced from a live historical USGS query
    bracketing the event date -- the DB's SeismicEvent table only holds
    events the rolling 15-min cron has seen since this corridor went live,
    not a real historical backfill, so it can't answer this on its own."""
    seismic_cfg = aoi.config_snapshot.get("data_sources", {}).get("usgs_earthquake")
    if seismic_cfg is None:
        return None
    raw = await fetch_earthquakes_window(
        lat, lon,
        radius_km=seismic_cfg["search_radius_km"],
        min_magnitude=seismic_cfg["min_magnitude"],
        start=event_date - timedelta(days=SEISMIC_LOOKBACK_DAYS),
        end=event_date,
    )
    features = raw.get("features", [])
    if not features:
        return 0.0  # real "checked, found none" zero -- same convention as the live engine

    total = 0.0
    for feature in features:
        props = feature["properties"]
        lon_e, lat_e, _depth = feature["geometry"]["coordinates"]
        occurred_at = datetime.fromtimestamp(props["time"] / 1000, tz=timezone.utc)
        distance_km = _distance_km(lat, lon, lat_e, lon_e)
        magnitude_component = max(0.0, min(1.0, (props["mag"] - 4.0) / 3.0))
        distance_decay = math.exp(-distance_km / 100.0)
        days_since = (event_date - occurred_at).total_seconds() / 86400.0
        time_decay = math.exp(-days_since / 30.0)
        total += magnitude_component * distance_decay * time_decay
    return min(1.0, total)


async def _historical_landslide_density_excluding_self(db: AsyncSession, aoi_id, exclude_event_id) -> float:
    """Same real count as the live `_historical_landslide_density`, but
    excluding the event being resimulated -- a segment's own historical
    event must not inflate its own backtest score."""
    result = await db.execute(
        select(func.count()).select_from(HistoricalLandslideEvent).where(
            HistoricalLandslideEvent.nearest_segment_aoi_id == aoi_id,
            HistoricalLandslideEvent.id != exclude_event_id,
        )
    )
    return float(result.scalar_one())


HISTORICAL_CALL_TIMEOUT_S = 90.0
# Sentinel-2 NDVI/BSI needs its own, much larger budget. It is the only
# `_run_with_hard_timeout` user that reads TWO full remote rasters per call
# (current + previous scene, for the vegetation-loss diff); each read was
# live-measured at 21-31s on its own, so two reads plus the spawn context's
# re-import of the parent module routinely exceeded the 90s shared bound as
# soon as several training points ran concurrently -- which is how every
# calibration/extraction run executes. That produced a *silent* None
# (indistinguishable from "no imagery exists"), and is why vegetation_loss /
# bare_soil_index sat at 0-2% availability while the STAC search was in fact
# returning real scenes days before each event.
NDVI_BSI_CALL_TIMEOUT_S = 360.0
# earthaccess/CMR (SMAP) and pystac_client (Sentinel-2 STAC) calls, unlike
# this module's httpx-based calls, don't take an explicit request timeout.
# An earlier version of this bound used `asyncio.wait_for(asyncio.to_thread(...))`,
# which live-verified does NOT actually recover from a hang: cancelling the
# wrapping task only stops *waiting*, it never frees the underlying thread
# pool worker -- a real stuck earthaccess/fsspec remote read was observed
# blocked for 60+ minutes with zero CPU-time growth, well past its 90s
# asyncio timeout, silently, no error, no log line. A real OS-level
# `process.terminate()` (see `_run_with_hard_timeout` below) is the only
# mechanism found that actually recovers.


def _hard_timeout_worker(fn, args, result_queue) -> None:
    try:
        result_queue.put(("ok", fn(*args)))
    except Exception as exc:  # noqa: BLE001 -- surfaced to the parent as a failure, not silently lost
        result_queue.put(("error", f"{type(exc).__name__}: {exc}"))


def _run_with_hard_timeout(fn, args: tuple, timeout_s: float):
    """Runs `fn(*args)` in a fresh subprocess with a real OS-level timeout.
    `fn` and every item in `args` must be picklable (spawn context) -- plain
    functions/primitives only, not open file handles or DB sessions.

    Every failure path is LOGGED, not just turned into None. A bare None here
    is indistinguishable from "the source genuinely has no data for this
    point", so an unlogged failure silently degrades a factor to permanently
    unavailable -- exactly how vegetation_loss/bare_soil_index came to sit at
    0-2% availability while the underlying STAC search was working fine."""
    name = getattr(fn, "__name__", repr(fn))
    ctx = multiprocessing.get_context("spawn")
    result_queue = ctx.Queue()
    process = ctx.Process(target=_hard_timeout_worker, args=(fn, args, result_queue))
    process.start()
    process.join(timeout=timeout_s)
    if process.is_alive():
        process.terminate()
        process.join(timeout=5)
        if process.is_alive():
            process.kill()
        logger.warning("%s exceeded its %.0fs hard timeout -- factor degraded to unavailable", name, timeout_s)
        return None
    try:
        status, payload = result_queue.get_nowait()
    except Exception:  # noqa: BLE001 -- queue empty (process died before putting anything) is a real possible outcome
        logger.warning("%s subprocess died without a result (exitcode=%s) -- factor degraded to unavailable",
                       name, process.exitcode)
        return None
    if status != "ok":
        logger.warning("%s failed: %s -- factor degraded to unavailable", name, payload)
        return None
    return payload


def _fetch_smap_value_for_day(day: datetime, bbox: tuple, lat: float, lon: float) -> float | None:
    """Combines smap.py's search/open/extract/close into one call, so the
    whole thing can run inside a single `_run_with_hard_timeout` subprocess
    -- an open h5py.File handle can't be passed back across a process
    boundary, so open+extract+close all have to happen on the same side."""
    day_file = _search_and_open_day(day, bbox)
    if day_file is None:
        return None
    try:
        return _extract_from_open_day(day_file, lat, lon)
    finally:
        day_file.close()


async def _historical_soil_moisture(lat: float, lon: float, event_date: datetime) -> tuple[float | None, str]:
    """Real historical reconstruction: reuses smap.py's day-searching
    primitives unmodified (`_search_and_open_day`/`_extract_from_open_day`,
    both already date-parameterized), searching backward from event_date
    instead of from now() -- same lookback window the live SMAP ingestion
    uses to cover real orbit/swath coverage gaps.

    Real SMAP preferred (finer ~9km resolution, direct satellite retrieval)
    but only reaches 2015-01-31 onward -- falls back to real ERA5
    reanalysis soil moisture (`thaw_depth.historical_era5_soil_moisture`,
    coarser ~31km, model-derived) for any date SMAP can't cover, rather
    than returning real None for the 62% of this codebase's training
    points that predate SMAP's launch entirely. Returns
    (value_or_None, source_label) -- never silently drops which real
    source (or neither) actually backed the value."""
    bbox = (lon - SMAP_POINT_BBOX_DEG, lat - SMAP_POINT_BBOX_DEG, lon + SMAP_POINT_BBOX_DEG, lat + SMAP_POINT_BBOX_DEG)
    for offset in range(0, SMAP_LOOKBACK_DAYS):
        day = (event_date - timedelta(days=offset)).replace(hour=0, minute=0, second=0, microsecond=0)
        value = await asyncio.to_thread(
            _run_with_hard_timeout, _fetch_smap_value_for_day, (day, bbox, lat, lon), HISTORICAL_CALL_TIMEOUT_S,
        )
        if value is not None:
            return value, "real_smap_9km"

    era5_value = await historical_era5_soil_moisture(lat, lon, event_date)
    if era5_value is not None:
        return era5_value, "real_era5_reanalysis_31km"
    return None, "tier2_not_built"


def _point_bbox(lat: float, lon: float) -> tuple[float, float, float, float]:
    return (lon - POINT_BBOX_DEG, lat - POINT_BBOX_DEG, lon + POINT_BBOX_DEG, lat + POINT_BBOX_DEG)


def _mean_ndvi_bsi_for_item(item, bbox: tuple[float, float, float, float]) -> tuple[float | None, float | None]:
    """Real per-item NDVI/BSI mean, computed directly against the STAC item's
    own asset hrefs with the exact same core math the live event-driven path
    uses (`vegetation_index/service.py`, `bare_soil_index/service.py`) --
    just called synchronously here instead of via the event bus."""
    assets = item.assets
    if "red" not in assets or "nir" not in assets:
        return None, None
    nir, transform, crs = read_window(assets["nir"].href, bbox)
    red, _, _ = read_window(assets["red"].href, bbox)
    n, m = min(nir.shape[0], red.shape[0]), min(nir.shape[1], red.shape[1])
    nir, red = nir[:n, :m], red[:n, :m]
    ndvi_mean = float(np.nanmean(compute_ndvi(nir, red)))

    bsi_mean = None
    if "blue" in assets and "swir16" in assets:
        blue, _, _ = read_window(assets["blue"].href, bbox)
        blue = blue[:n, :m]
        swir_native, swir_transform, swir_crs = read_window(assets["swir16"].href, bbox)
        swir = resample_to_match(
            swir_native.astype(np.float64), swir_transform, swir_crs, (n, m), transform, crs, categorical=False,
        )
        bsi_mean = float(np.nanmean(compute_bsi(swir, red, nir, blue)))
    return ndvi_mean, bsi_mean


def _fetch_ndvi_bsi_for_point(
    stac_url: str, bbox: tuple, max_cloud_cover: float, start: str, end: str,
) -> tuple[float | None, float | None]:
    """Combines the STAC search and both items' NDVI/BSI extraction into one
    call, so the whole thing can run inside a single `_run_with_hard_timeout`
    subprocess -- same reasoning as `_fetch_smap_value_for_day`."""
    items = search_scenes(
        stac_url, bbox, ["sentinel-2-l2a"], max_cloud_cover, max_items_per_collection=2, datetime_range=f"{start}/{end}",
    )
    if not items:
        return None, None

    current_ndvi, current_bsi = _mean_ndvi_bsi_for_item(items[0], bbox)
    vegetation_loss = None
    if len(items) > 1 and current_ndvi is not None:
        previous_ndvi, _ = _mean_ndvi_bsi_for_item(items[1], bbox)
        if previous_ndvi is not None:
            vegetation_loss = current_ndvi - previous_ndvi
    return vegetation_loss, current_bsi


async def _historical_ndvi_bsi_factors(aoi: AOI, lat: float, lon: float, event_date: datetime) -> dict[str, float | None]:
    """Real historical reconstruction: searches Element84's public Sentinel-2
    STAC (same no-auth endpoint `sentinel_stac.py` uses live) in a window
    ending just after event_date, and diffs the two most recent real scenes
    found -- same "current vs. whatever the previous real observation was"
    semantics `vegetation_change_detection` already uses live, just anchored
    to a historical date instead of "now". bare_soil_index only needs the
    single most recent scene, matching the live factor (a snapshot, not a
    diff)."""
    settings = get_settings()
    cfg = aoi.config_snapshot.get("data_sources", {}).get("sentinel_stac", {})
    max_cloud_cover = cfg.get("max_cloud_cover_pct", 40)
    bbox = _point_bbox(lat, lon)
    start = (event_date - timedelta(days=NDVI_BSI_LOOKBACK_DAYS)).date().isoformat()
    end = (event_date + timedelta(days=NDVI_BSI_FORWARD_DAYS)).date().isoformat()

    result = await asyncio.to_thread(
        _run_with_hard_timeout, _fetch_ndvi_bsi_for_point,
        (settings.sentinel_stac_url, bbox, max_cloud_cover, start, end), NDVI_BSI_CALL_TIMEOUT_S,
    )
    if result is None:
        return {"vegetation_loss": None, "bare_soil_index": None}
    vegetation_loss, bare_soil_index = result
    return {"vegetation_loss": vegetation_loss, "bare_soil_index": bare_soil_index}


# Disclosed fallback tolerance: if no processed job's real [reference,
# secondary] acquisition window exactly brackets event_date, a job whose
# window sits close by (within this many days either side) is used instead
# -- still real, measured deformation, just from a baseline that sits near
# the event rather than straddling it exactly. Historical-reconstruction
# use only (backtest.py/calibration) -- the live engine's own InSAR lookup
# (`service._insar_deformation_mm`) always wants the latest real metric
# regardless, so has no notion of "bracketing" to begin with.
INSAR_DATE_TOLERANCE_DAYS = 5


async def _historical_insar_deformation(
    db: AsyncSession, aoi_id, event_date: datetime, date_tolerance_days: int = INSAR_DATE_TOLERANCE_DAYS
) -> float | None:
    """Real lookup, never a real submission: returns a completed HyP3 job's
    mean LOS displacement for this segment -- populated only by a targeted,
    bounded backfill (`backfill_corridor_insar_history.py` for the corridor
    backtest, `scripts/insar_training_backfill.py` for the regional
    calibration set), never submitted here (see this module's docstring for
    why a per-event auto-submit was deliberately not built).

    Prefers an exact bracket (event_date inside [reference_acquired_at,
    secondary_acquired_at], shortest baseline as tie-break, same as before);
    falls back to the nearest job within `date_tolerance_days` of the
    bracket if no exact one exists, rather than leaving a real nearby
    measurement unused over a few days' difference."""
    rows = (
        await db.execute(
            select(InSARDeformationMetric, InSARJob)
            .join(InSARJob, InSARDeformationMetric.insar_job_id == InSARJob.id)
            .where(InSARDeformationMetric.aoi_id == aoi_id, InSARJob.status == "processed")
        )
    ).all()
    if not rows:
        return None

    def _distance_days(job: InSARJob) -> float:
        if job.reference_acquired_at <= event_date <= job.secondary_acquired_at:
            return 0.0
        if event_date < job.reference_acquired_at:
            return (job.reference_acquired_at - event_date).total_seconds() / 86400.0
        return (event_date - job.secondary_acquired_at).total_seconds() / 86400.0

    candidates = [(metric, job, _distance_days(job)) for metric, job in rows]
    within_tolerance = [c for c in candidates if c[2] <= date_tolerance_days]
    if not within_tolerance:
        return None

    within_tolerance.sort(key=lambda c: (c[2], c[1].temporal_baseline_days))
    best_metric, _best_job, _best_distance = within_tolerance[0]
    return best_metric.mean_los_displacement_mm


async def resimulate_event(db: AsyncSession, event: HistoricalLandslideEvent) -> dict:
    if event.event_date is None or event.nearest_segment_aoi_id is None:
        return {
            "event_id": str(event.id), "title": event.title, "skipped": True,
            "reason": "no real event_date or no nearest segment on this record",
        }

    aoi = (await db.execute(select(AOI).where(AOI.id == event.nearest_segment_aoi_id))).scalar_one_or_none()
    if aoi is None or "landslide_hazard_thresholds" not in aoi.config_snapshot:
        return {
            "event_id": str(event.id), "title": event.title, "skipped": True,
            "reason": "nearest segment AOI missing or not a corridor segment",
        }

    thresholds = aoi.config_snapshot["landslide_hazard_thresholds"]
    weights = aoi.config_snapshot["landslide_hazard_weights"]
    lat, lon = aoi_representative_point(aoi)
    event_date = event.event_date

    terrain = await _terrain_factors(db, aoi.id)
    hydrology = await _hydrology_factors(db, aoi.id)
    rainfall = await _historical_rainfall_factors(db, aoi, lat, lon, event_date)
    seismic = await _historical_seismic_score(aoi, lat, lon, event_date)
    fault_km = await _distance_to_nearest_fault_km(db, aoi)
    density = await _historical_landslide_density_excluding_self(db, aoi.id, event.id)
    soil_moisture, soil_moisture_source = await _historical_soil_moisture(lat, lon, event_date)
    thaw_depth, thaw_depth_source, _proxy_index = await _historical_thaw_depth(
        db, aoi, lat, lon, event_date, rainfall, soil_moisture
    )
    ndvi_bsi = await _historical_ndvi_bsi_factors(aoi, lat, lon, event_date)
    insar_value = await _historical_insar_deformation(db, aoi.id, event_date)

    real_values: dict[str, tuple[float | None, str]] = {
        "slope": (terrain["slope"][0], "current_terrain_reused_static"),
        "curvature": (terrain["curvature"][0], "current_terrain_reused_static"),
        "terrain_roughness": (terrain["terrain_roughness"][0], "current_terrain_reused_static"),
        "relative_relief": (terrain["relative_relief"][0], "current_terrain_reused_static"),
        "rainfall_7d": (rainfall["rainfall_7d"], "historical_open_meteo_archive"),
        "monthly_rainfall_anomaly": (rainfall["monthly_rainfall_anomaly"], "historical_archive_vs_current_climatology"),
        "soil_moisture": (soil_moisture, soil_moisture_source),
        "vegetation_loss": (ndvi_bsi["vegetation_loss"], "historical_sentinel2_stac"),
        "bare_soil_index": (ndvi_bsi["bare_soil_index"], "historical_sentinel2_stac"),
        "drainage_density": (hydrology["drainage_density"][0], "current_hydrology_reused_static"),
        "toe_erosion_proxy": (hydrology["toe_erosion_proxy"][0], "current_hydrology_reused_static"),
        "insar_deformation": (
            (insar_value, "historical_hyp3_backfill") if insar_value is not None else (None, "tier2_not_built")
        ),
        "seismic_activity": (seismic, "historical_usgs_window_query"),
        "distance_to_fault_km": (fault_km, "current_faults_reused_static"),
        "historical_landslide_density": (density, "historical_excluding_self"),
        "freeze_thaw_frequency": (thaw_depth, thaw_depth_source),
    }

    factors = []
    for name, (raw_value, data_source) in real_values.items():
        t = thresholds[name]
        factors.append(FactorInput(
            name=name, available=raw_value is not None, raw_value=raw_value,
            weight=weights[name], data_source=data_source, low=t["low"], high=t["high"],
        ))

    result = compute_risk_score(factors, aoi.config_snapshot["landslide_hazard_level_cutoffs"])

    return {
        "event_id": str(event.id),
        "title": event.title,
        "event_date": event_date.isoformat(),
        "segment_code": aoi.code,
        "skipped": False,
        "resimulated_score": result.overall_score,
        "resimulated_risk_level": result.risk_level,
        "resimulated_confidence_pct": result.confidence_pct,
        "flagged_elevated_or_above": result.risk_level in ("elevated", "high", "critical"),
        "factors": [
            {
                "factor_name": c.name, "available": c.available, "raw_value": c.raw_value,
                "normalized_score": c.normalized_score, "weight": c.weight, "data_source": c.data_source,
            }
            for c in result.contributions
        ],
    }


def summarize_backtest_results(results: list[dict], total_events: int) -> dict:
    """Shared aggregate-stats tail for a batch of `resimulate_event`/skip
    results -- factored out so `run_backtest_checkpointed.py` (an incrementally
    checkpointed, resumable runner for slow/flaky-network environments) can
    report the exact same recall/caveat shape as this live endpoint, on
    however many events have been resimulated so far, not just on a
    complete batch."""
    scored = [r for r in results if not r["skipped"]]
    missed = [r for r in scored if not r["flagged_elevated_or_above"]]

    return {
        "total_events": total_events,
        "scored_events": len(scored),
        "skipped_events": len(results) - len(scored),
        "recall_elevated_or_above": (len(scored) - len(missed)) / len(scored) if scored else None,
        "missed_events": [
            {
                "title": r["title"], "event_date": r["event_date"], "segment_code": r["segment_code"],
                "resimulated_risk_level": r["resimulated_risk_level"], "resimulated_score": r["resimulated_score"],
            }
            for r in missed
        ],
        "sample_size_caveat": (
            f"n={len(scored)} real historical events resimulated -- not statistically powered. "
            "COOLR only records positive events, so a real false-positive rate / precision isn't "
            "computable from this data alone, only recall on these known positives is. "
            "soil_moisture/vegetation_loss/bare_soil_index are real historical SMAP/Sentinel-2 "
            "reconstructions now, not Tier-2-deferred. "
            f"{', '.join(TIER2_DEFERRED_FACTORS)} is real only where a targeted, bounded HyP3 backfill "
            "(backfill_corridor_insar_history.py) already brackets the event's date, else still "
            "unavailable -- resimulated confidence_pct reflects real per-event coverage, not a fixed cap."
        ),
        "events": results,
    }


async def backtest_all_events(db: AsyncSession, corridor: Corridor) -> dict:
    events = (
        await db.execute(select(HistoricalLandslideEvent).where(HistoricalLandslideEvent.corridor_id == corridor.id))
    ).scalars().all()

    results = []
    for e in events:
        try:
            results.append(await resimulate_event(db, e))
        except Exception as exc:  # noqa: BLE001 -- surfaced per-event, not silently swallowed, doesn't abort the batch
            results.append({"event_id": str(e.id), "title": e.title, "skipped": True, "reason": f"{type(exc).__name__}: {exc}"})

    return summarize_backtest_results(results, len(events))
