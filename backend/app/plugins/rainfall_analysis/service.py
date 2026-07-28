"""Orchestrates the rainfall_analysis plugin: computes 24h/3d/7d cumulative
rainfall from real, already-ingested WeatherObservation rows (Open-Meteo),
and a monthly anomaly against a real climatological baseline fetched once
from Open-Meteo's historical Archive API and cached in RainfallClimatology
(refreshed only occasionally -- climatology doesn't change day to day)."""

import calendar
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import aoi_representative_point
from app.db.models.aoi import AOI
from app.db.models.metrics import RainfallClimatology, RainfallMetric
from app.db.models.weather import WeatherForecast, WeatherObservation
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.types import EventPayload, EventType
from app.ingestion.common import active_aois_for_source
from app.plugins.rainfall_analysis.core import cumulative_precipitation_mm, monthly_anomaly_pct

# ~5.5km grid -- fine enough that nearby-but-distinct training/backtest points
# still get an effectively point-accurate climatology (rainfall totals don't
# meaningfully vary at this scale), coarse enough that points clustered in the
# same valley/corridor share one real fetch instead of each redoing their own
# CLIMATOLOGY_YEARS_BACK-year pull. Same grid-snapping pattern as
# `ingestion.era5._grid_cell`, just a finer cell size to match this factor's
# own point-level (not ERA5-reanalysis-level) resolution.
CLIMATOLOGY_GRID_SIZE_DEG = 0.05

PLUGIN_NAME = "rainfall_analysis"
PLUGIN_VERSION = "0.1.0"

# A real, disclosed v1 choice: 10 complete calendar years immediately before
# the current one. WMO's standard "climate normal" window is 30 years;
# Open-Meteo's ERA5-based archive supports that depth too, but 10 years is a
# reasonable real baseline for v1 and each sampled year is a real historical
# total, not an invented average -- revisit if a longer window is needed.
CLIMATOLOGY_YEARS_BACK = 10
# Re-fetch a cached climatology after this many days -- climatology is
# effectively static, so this just guards against a baseline never refreshing.
CLIMATOLOGY_MAX_AGE_DAYS = 180


ARCHIVE_FETCH_ATTEMPTS = 3


def _climatology_grid_cell(lat: float, lon: float) -> tuple[float, float]:
    return (
        round(lat / CLIMATOLOGY_GRID_SIZE_DEG) * CLIMATOLOGY_GRID_SIZE_DEG,
        round(lon / CLIMATOLOGY_GRID_SIZE_DEG) * CLIMATOLOGY_GRID_SIZE_DEG,
    )


async def _fetch_month_total_mm(lat: float, lon: float, year: int, month: int) -> float | None:
    """A single calendar month's real Open-Meteo total, on-disk cached by
    grid cell/year/month (not by aoi_id, unlike `RainfallClimatology` --
    ephemeral per-point training/backtest AOIs each get a unique aoi_id, so
    an aoi_id-keyed cache never lets nearby points share this fetch; this
    file cache does, the same reuse `_era5_cache`/`_dem_tile_cache` already
    give the other historical-reconstruction factors)."""
    settings = get_settings()
    grid_lat, grid_lon = _climatology_grid_cell(lat, lon)
    cache_path = (
        Path(settings.data_dir) / "_climatology_cache" / f"{grid_lat}_{grid_lon}_{year:04d}_{month:02d}.json"
    )
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached["total_mm"]

    days_in_month = calendar.monthrange(year, month)[1]
    start_date = f"{year:04d}-{month:02d}-01"
    end_date = f"{year:04d}-{month:02d}-{days_in_month:02d}"
    # Real transient ConnectTimeout/ConnectError observed live hitting this
    # host repeatedly when called in a tight loop (e.g. 10 years for one
    # climatology, or the hazard-engine backtest's ~100+ calls across 14
    # events) -- retried rather than failing the whole batch on one flaky
    # connection, same resilience already used elsewhere (soilgrids.py, era5.py).
    last_exc: Exception | None = None
    data = None
    for _attempt in range(ARCHIVE_FETCH_ATTEMPTS):
        try:
            async with httpx.AsyncClient(timeout=30) as client:
                resp = await client.get(
                    settings.open_meteo_archive_url,
                    params={
                        "latitude": lat, "longitude": lon,
                        "start_date": start_date, "end_date": end_date,
                        "daily": "precipitation_sum", "timezone": "UTC",
                    },
                )
                resp.raise_for_status()
                data = resp.json()
            break
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
            last_exc = exc
            continue
    if data is None:
        raise last_exc
    daily = data.get("daily", {}).get("precipitation_sum")
    total_mm: float | None
    if not daily:
        total_mm = None
    else:
        values = [v for v in daily if v is not None]
        total_mm = sum(values) if values else None

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"total_mm": total_mm}), encoding="utf-8")
    return total_mm


async def ensure_climatology(
    db: AsyncSession, aoi: AOI, month: int, lat: float, lon: float, anchor_date: datetime | None = None
) -> RainfallClimatology | None:
    """`anchor_date` anchors the CLIMATOLOGY_YEARS_BACK-year window to a
    historical reference point (an event's own date) instead of `now` --
    required for backtest/calibration reconstruction. Without it, a fix
    landed here 2026-07-15 for a real, confirmed bug: `years` was always
    `[now.year - 10, now.year)` regardless of which historical event was
    being scored, so e.g. a 2015 event's `monthly_rainfall_anomaly` was being
    compared against a 2016-2025 "baseline" -- years mostly or entirely AFTER
    the event, future-data leakage into a factor used by both the published
    corridor backtest and the regional weight calibration.

    When `anchor_date` is set, the AOI-scoped DB cache below is looked up
    (needed to respect the `(aoi_id, month)` unique constraint -- update, not
    duplicate-insert) but never trusted as "fresh enough" to return as-is:
    a real corridor segment AOI can be resimulated for multiple historical
    events sharing the same calendar month but different years, and the
    cached row has no anchor-year column to tell those apart. The on-disk
    `_fetch_month_total_mm` cache (keyed by grid cell/year/month, not aoi_id)
    is what gives real reuse across events/training points for anchored
    calls instead."""
    existing = (
        await db.execute(
            select(RainfallClimatology).where(
                RainfallClimatology.aoi_id == aoi.id, RainfallClimatology.month == month
            )
        )
    ).scalar_one_or_none()
    now = datetime.now(timezone.utc)
    if anchor_date is None and existing is not None and (now - existing.computed_at) < timedelta(days=CLIMATOLOGY_MAX_AGE_DAYS):
        return existing

    anchor_year = (anchor_date or now).year
    years = range(anchor_year - CLIMATOLOGY_YEARS_BACK, anchor_year)
    totals = []
    for year in years:
        total = await _fetch_month_total_mm(lat, lon, year, month)
        if total is not None:
            totals.append(total)

    if not totals:
        return existing  # keep a stale baseline over none, if one exists; otherwise None

    mean_mm = sum(totals) / len(totals)
    if existing is None:
        existing = RainfallClimatology(
            aoi_id=aoi.id, month=month, mean_monthly_precip_mm=mean_mm,
            sample_year_count=len(totals), source="open_meteo_archive", computed_at=now,
        )
        db.add(existing)
    else:
        existing.mean_monthly_precip_mm = mean_mm
        existing.sample_year_count = len(totals)
        existing.computed_at = now
    await db.flush()
    return existing


async def compute_rainfall_metrics(db: AsyncSession, aoi: AOI) -> dict:
    lat, lon = aoi_representative_point(aoi)
    now = datetime.now(timezone.utc)

    lookback_start = now - timedelta(days=35)
    rows = (
        await db.execute(
            select(WeatherObservation.observed_at, WeatherObservation.precipitation_mm)
            .where(
                WeatherObservation.aoi_id == aoi.id,
                # Explicit: weather_observations also holds a "gpm_imerg"
                # source for the same AOI/dates as a cross-validation series
                # (see ingestion/gpm_imerg.py) -- summing both would double
                # count overlapping days. Open-Meteo is the primary source
                # here (finer time resolution, no download/EULA dependency).
                WeatherObservation.source == "open_meteo",
                WeatherObservation.observed_at >= lookback_start,
            )
            .order_by(WeatherObservation.observed_at)
        )
    ).all()
    observations = [(row.observed_at, row.precipitation_mm) for row in rows]

    rainfall_24h = cumulative_precipitation_mm(observations, now - timedelta(hours=24))
    rainfall_3d = cumulative_precipitation_mm(observations, now - timedelta(days=3))
    rainfall_7d = cumulative_precipitation_mm(observations, now - timedelta(days=7))

    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    month_to_date = cumulative_precipitation_mm(observations, month_start)

    climatology = await ensure_climatology(db, aoi, now.month, lat, lon)
    anomaly_pct = None
    baseline_mm = None
    if climatology is not None:
        days_in_month = calendar.monthrange(now.year, now.month)[1]
        elapsed_days = now.day
        anomaly_pct = monthly_anomaly_pct(
            month_to_date, climatology.mean_monthly_precip_mm, elapsed_days, days_in_month
        )
        baseline_mm = climatology.mean_monthly_precip_mm

    metric = RainfallMetric(
        aoi_id=aoi.id,
        computed_at=now,
        rainfall_24h_mm=rainfall_24h,
        rainfall_3d_mm=rainfall_3d,
        rainfall_7d_mm=rainfall_7d,
        month_to_date_mm=month_to_date,
        monthly_anomaly_pct=anomaly_pct,
        baseline_mean_monthly_mm=baseline_mm,
        method=f"{PLUGIN_NAME}/{PLUGIN_VERSION}",
    )
    db.add(metric)
    await db.commit()

    await publish_event(
        db, EventType.METRICS_RAINFALL_RECALCULATED,
        EventPayload(
            aoi_id=aoi.id,
            data={
                "rainfall_24h_mm": rainfall_24h,
                "rainfall_3d_mm": rainfall_3d,
                "rainfall_7d_mm": rainfall_7d,
                "monthly_anomaly_pct": anomaly_pct,
            },
        ),
    )

    return {
        "rainfall_24h_mm": rainfall_24h,
        "rainfall_3d_mm": rainfall_3d,
        "rainfall_7d_mm": rainfall_7d,
        "month_to_date_mm": month_to_date,
        "monthly_anomaly_pct": anomaly_pct,
        "baseline_mean_monthly_mm": baseline_mm,
        "climatology_available": climatology is not None,
    }


# 7 days -- matches Open-Meteo's own forecast ceiling (open_meteo.py's ingest
# requests forecast_days=7, so no forecast row exists beyond this) and,
# because the landslide hazard engine's forecast factor gathering reuses the
# rainfall_7d factor slot's calibrated low/high thresholds unchanged (see
# landslide_hazard_engine.service._rainfall_factors_forecast), the projected
# sum must cover the SAME 7-day window the calibration was fit against --
# any other horizon would score a differently-scaled number against a
# threshold calibrated for 7 days.
FORECAST_HORIZON_HOURS = 168

# The rainfall_7d factor's low/high normalization bounds were calibrated
# against a 7-day cumulative sum, so every forecast horizon must score a
# 7-day-wide accumulation regardless of its lead time. This is that window
# length (7 days = 168h). It equals FORECAST_HORIZON_HOURS only by
# coincidence -- one is the forecast *ceiling* (no forecast row exists past
# it), this is the *accumulation width* the calibration fixes -- so they're
# kept as separate names.
RAINFALL_ACCUMULATION_HOURS = 168


async def compute_rainfall_forecast_metrics(db: AsyncSession, aoi: AOI, horizon_hours: int = FORECAST_HORIZON_HOURS) -> dict | None:
    """`rainfall_forecast_mm` is a real rolling 7-day accumulation ENDING at
    `horizon_hours` ahead: the observed antecedent rain over the part of that
    window already in the past (WeatherObservation) plus the forecast rain
    over the part still ahead (WeatherForecast). This keeps every horizon a
    true 7-day sum, matching the rainfall_7d factor's 7-day-calibrated bounds
    (see the RAINFALL_ACCUMULATION_HOURS window below for why). At the 168h
    horizon the window starts at `now`, so it's purely forecast; shorter
    horizons blend in the real observed lead-in. Plus a projected monthly
    anomaly -- same `monthly_anomaly_pct` math as `compute_rainfall_metrics`.
    Returns None when no forecast has been ingested yet for this AOI (never
    fabricates a forecast).

    Deliberately read-only: unlike `compute_rainfall_metrics`, this does not
    persist a RainfallMetric row or publish an event -- it's a projection
    consumed directly by the hazard engine's forecast scoring path, not a
    replacement for the live nowcast metric."""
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
        return None

    lat, lon = aoi_representative_point(aoi)

    # Rolling 7-day accumulation window ENDING at the horizon, not a
    # future-only window sized to the lead time. The rainfall_7d factor's
    # low/high bounds are calibrated for a 7-day sum (RAINFALL_ACCUMULATION_HOURS),
    # so a 24h horizon scoring only 24h of forecast rain against that bound
    # would collapse -- reading "improving tomorrow" when nothing improved,
    # only the window shrank. Instead the window's past portion is the real
    # observed antecedent rain and its future portion the forecast tail; they
    # meet at `now`. At the 168h horizon window_start == now, so this
    # degenerates to the original pure-forecast 7-day window (unchanged
    # behaviour there); at shorter horizons the observed lead-in fills the
    # remainder -- the antecedent-rainfall treatment a landslide model needs,
    # since a slide responds to days of accumulated soil wetting, not just the
    # rain still in the forecast.
    window_start = horizon_end - timedelta(hours=RAINFALL_ACCUMULATION_HOURS)
    observed_lead_in_mm = cumulative_precipitation_mm(
        [
            (row.observed_at, row.precipitation_mm)
            for row in (
                await db.execute(
                    select(WeatherObservation.observed_at, WeatherObservation.precipitation_mm).where(
                        WeatherObservation.aoi_id == aoi.id,
                        WeatherObservation.source == "open_meteo",
                        WeatherObservation.observed_at > window_start,
                        WeatherObservation.observed_at <= now,
                    )
                )
            ).all()
        ],
        window_start,
    )
    forecast_tail_mm = cumulative_precipitation_mm(
        [
            (row.valid_at, row.precipitation_mm)
            for row in (
                await db.execute(
                    select(WeatherForecast.valid_at, WeatherForecast.precipitation_mm).where(
                        WeatherForecast.aoi_id == aoi.id,
                        WeatherForecast.source == "open_meteo",
                        WeatherForecast.forecast_issued_at == latest_issue,
                        WeatherForecast.valid_at > now,
                        WeatherForecast.valid_at <= horizon_end,
                    )
                )
            ).all()
        ],
        now,
    )
    rainfall_forecast_mm = observed_lead_in_mm + forecast_tail_mm

    # Projected monthly anomaly: real month-to-date observed rainfall so far,
    # plus real forecast rainfall for the remainder of the horizon that falls
    # within the current month (capped at month end so a horizon spanning
    # into next month doesn't attribute those days' rain to this month),
    # compared against the same climatology baseline prorated to the
    # equivalent elapsed-day fraction (today's elapsed days + the forecast
    # days included) -- same prorating discipline `monthly_anomaly_pct`
    # already applies to a plain nowcast.
    month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    days_in_month = calendar.monthrange(now.year, now.month)[1]
    month_end = month_start + timedelta(days=days_in_month)

    month_to_date_observed_mm = cumulative_precipitation_mm(
        [
            (row.observed_at, row.precipitation_mm)
            for row in (
                await db.execute(
                    select(WeatherObservation.observed_at, WeatherObservation.precipitation_mm).where(
                        WeatherObservation.aoi_id == aoi.id,
                        WeatherObservation.source == "open_meteo",
                        WeatherObservation.observed_at >= month_start,
                    )
                )
            ).all()
        ],
        month_start,
    )

    forecast_within_month_end = min(horizon_end, month_end)
    forecast_within_month_mm = cumulative_precipitation_mm(
        [
            (row.valid_at, row.precipitation_mm)
            for row in (
                await db.execute(
                    select(WeatherForecast.valid_at, WeatherForecast.precipitation_mm).where(
                        WeatherForecast.aoi_id == aoi.id,
                        WeatherForecast.source == "open_meteo",
                        WeatherForecast.forecast_issued_at == latest_issue,
                        WeatherForecast.valid_at > now,
                        WeatherForecast.valid_at <= forecast_within_month_end,
                    )
                )
            ).all()
        ],
        now,
    )

    climatology = await ensure_climatology(db, aoi, now.month, lat, lon)
    projected_anomaly_pct = None
    if climatology is not None:
        elapsed_days_projected = now.day + (forecast_within_month_end - now).total_seconds() / 86400.0
        projected_anomaly_pct = monthly_anomaly_pct(
            month_to_date_observed_mm + forecast_within_month_mm,
            climatology.mean_monthly_precip_mm,
            elapsed_days_projected,
            days_in_month,
        )

    return {
        "forecast_issued_at": latest_issue,
        "horizon_hours": horizon_hours,
        "rainfall_forecast_mm": rainfall_forecast_mm,
        "projected_monthly_anomaly_pct": projected_anomaly_pct,
        "climatology_available": climatology is not None,
    }


async def run_rainfall_analysis_for_all_active_aois() -> dict[str, dict]:
    sessionmaker = get_sessionmaker()
    results: dict[str, dict] = {}
    async with sessionmaker() as db:
        for aoi in await active_aois_for_source(db, "open_meteo"):
            results[aoi.code] = await compute_rainfall_metrics(db, aoi)
    return results


async def poll_rainfall_analysis(ctx) -> dict[str, dict]:
    return await run_rainfall_analysis_for_all_active_aois()
