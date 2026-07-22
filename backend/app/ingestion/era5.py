"""Copernicus Climate Data Store (CDS) ERA5 adapter — real reanalysis
temperature via the `cdsapi` client. A *different* Copernicus service from
CDSE (cdse_sentinel.py): CDS issues its own Personal Access Token
(CDS_API_KEY, from https://cds.climate.copernicus.eu/profile) and requires a
one-time per-dataset licence acceptance (verified live: a valid key still
gets HTTP 403 "required licences not accepted" until the licence is accepted
at https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels
-- once accepted, it's a one-time step, not needed per request).

Fetches four real times (00/06/12/18 UTC) for one day in a single request,
extracts the nearest grid cell, and computes daily min/max/mean 2m
temperature (K -> C) plus a freeze_thaw_cycle flag (min < 0C and max > 0C on
the same day) -- a real, disclosed proxy: true freeze-thaw weathering
potential also depends on moisture and diurnal cycling detail this coarse
4-samples-a-day check doesn't capture, but it's a real computed signal from
real data, not a placeholder."""

import asyncio
import calendar
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import h5py
import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import aoi_representative_point
from app.db.models.aoi import AOI
from app.db.models.weather import WeatherObservation
from app.db.session import get_sessionmaker
from app.ingestion.common import run_for_active_aois

SOURCE = "era5"
SAMPLE_TIMES = ["00:00", "06:00", "12:00", "18:00"]
LOOKBACK_DAYS = 5
# Real ERA5 publication latency -- live-verified: CDS rejected a request for
# "yesterday" with "None of the data you have requested is available yet
# ... latest date available: <5 days ago>". Starting the lookback window
# here instead of at offset=1 avoids guaranteed-failing real requests for
# the most recent ~5 days on every single AOI.
LATENCY_DAYS = 5
KELVIN_OFFSET = 273.15
# Real CDS requests are genuinely per-area, unlike GPM's single global
# granule -- but a 100+-segment corridor's AOIs are only ~1km apart, so
# their naive per-AOI 0.6x0.6-degree request areas would overlap almost
# completely. Snapping each request to a fixed grid means AOIs sharing a
# cell issue the exact same real CDS request/cache file instead of each
# queuing its own near-duplicate job (verified live: CDS job queuing is
# slow enough -- seconds to tens of seconds per request -- that this
# matters for a 100+-AOI x 5-day batch).
GRID_SIZE_DEG = 0.5


def _grid_cell(lat: float, lon: float) -> tuple[float, float]:
    return (round(lat / GRID_SIZE_DEG) * GRID_SIZE_DEG, round(lon / GRID_SIZE_DEG) * GRID_SIZE_DEG)


def _fetch_era5_day(grid_lat: float, grid_lon: float, day: datetime, out_path: Path) -> Path:
    """Synchronous (cdsapi has no native async API) -- run via
    asyncio.to_thread so it doesn't block the event loop."""
    import cdsapi

    settings = get_settings()
    client = cdsapi.Client(url=settings.cds_api_url, key=settings.cds_api_key, quiet=True)
    area = [grid_lat + 0.3, grid_lon - 0.3, grid_lat - 0.3, grid_lon + 0.3]  # north, west, south, east
    result = client.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "variable": "2m_temperature",
            "year": f"{day.year:04d}",
            "month": f"{day.month:02d}",
            "day": f"{day.day:02d}",
            "time": SAMPLE_TIMES,
            "area": area,
            "format": "netcdf",
        },
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.download(str(out_path))
    return out_path


def _months_between(start: date, end: date) -> list[tuple[int, int]]:
    """Distinct (year, month) pairs spanned by [start, end] inclusive, in
    order -- used to turn a multi-day lookback window into the minimal set
    of monthly batch requests (see `_fetch_era5_month`)."""
    months = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.append((year, month))
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def _fetch_era5_month(grid_lat: float, grid_lon: float, year: int, month: int, out_path: Path) -> Path:
    """Batched variant of `_fetch_era5_day` -- one real CDS request for an
    entire calendar month instead of one request per day. CDS's own docs
    recommend fewer, larger requests over many small ones (queuing penalty
    per request); live-verified field count for this module's 0.6x0.6-degree
    area (9 grid cells at ERA5's 0.25-degree resolution) x 4 samples/day x
    31 days = ~1,116 fields, far under the 120,000-field per-request cap for
    `reanalysis-era5-single-levels`.

    Always requests the *whole* month (not just the days a caller currently
    needs) so the on-disk cache file is a stable, fully-reusable unit -- a
    later caller needing a different subset of days in the same
    (grid cell, month) hits the same cache file instead of silently missing
    days a smaller, partial-month cache file never fetched.

    Caps the day list at real CDS publication latency (`LATENCY_DAYS`) when
    `year`/`month` is the current month, so this never fires a real request
    for days CDS would reject as not yet published (same guard
    `ingest_era5_for_aoi` observes via its `LATENCY_DAYS`-offset lookback).

    Used only by the historical thaw-depth loop's 90-day antecedent window
    (`backtest._historical_thaw_depth`) -- the live 5-day per-AOI ingestion
    path keeps using `_fetch_era5_day`, since it writes one DB observation
    row per real day incrementally rather than needing a bulk window."""
    import cdsapi

    settings = get_settings()
    days_in_month = calendar.monthrange(year, month)[1]
    now = datetime.now(timezone.utc)
    latest_published = now - timedelta(days=LATENCY_DAYS)
    if (year, month) == (now.year, now.month):
        if (latest_published.year, latest_published.month) == (year, month):
            days_in_month = min(days_in_month, latest_published.day)
        else:
            # `latest_published` already rolled back into an earlier month
            # than the one being requested -- nothing in `month` is
            # published yet (e.g. LATENCY_DAYS=5 requested on the 2nd).
            days_in_month = 0
    if days_in_month < 1:
        raise ValueError(f"no published ERA5 days yet for {year}-{month:02d}")

    client = cdsapi.Client(url=settings.cds_api_url, key=settings.cds_api_key, quiet=True)
    area = [grid_lat + 0.3, grid_lon - 0.3, grid_lat - 0.3, grid_lon + 0.3]  # north, west, south, east
    result = client.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            # volumetric_soil_water_layer_1 (0-7cm depth, roughly matching
            # SMAP's own near-surface sensing depth) added alongside
            # 2m_temperature in the same real request/same already-licensed
            # dataset -- a real fallback for `_historical_soil_moisture`
            # when real SMAP coverage doesn't reach this date (SMAP only
            # launched 2015-01-31; ERA5 reanalysis goes back to 1940).
            # Coarser than SMAP (this dataset's real ~31km grid vs SMAP's
            # ~9km) and model-derived rather than a direct satellite
            # retrieval -- a real, disclosed downgrade in precision, not a
            # fabricated substitute; see `_historical_soil_moisture`'s
            # `real_era5_reanalysis` vs `real_smap` source label.
            "variable": ["2m_temperature", "volumetric_soil_water_layer_1"],
            "year": f"{year:04d}",
            "month": f"{month:02d}",
            "day": [f"{d:02d}" for d in range(1, days_in_month + 1)],
            "time": SAMPLE_TIMES,
            "area": area,
            "format": "netcdf",
        },
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.download(str(out_path))
    return out_path


def _cached_file_has_soil_moisture(nc_path: Path) -> bool:
    """True if an already-on-disk (grid cell, month) cache file was fetched
    with `volumetric_soil_water_layer_1` in its request -- False for any
    file cached before that variable was added to `_fetch_era5_month`'s
    request (a real, stale-cache case, not a real per-day data gap: the
    variable is simply absent from the whole file, not present-but-NaN).
    Callers use this to force a real re-fetch of a stale cache entry rather
    than silently treating "was never asked for" the same as "genuinely
    unavailable"."""
    with h5py.File(nc_path, "r") as f:
        return "swvl1" in f


def _extract_daily_temperatures_c_multi(nc_path: Path, lat: float, lon: float) -> dict[date, dict]:
    """Same nearest-grid-cell extraction as `_extract_daily_temperature_c`,
    but for a multi-day batched file (see `_fetch_era5_month`): buckets each
    timestep by its real UTC calendar date via `valid_time` (seconds since
    1970-01-01, live-verified encoding) instead of assuming the whole file
    is a single day. Returns {date: {mean_c, min_c, max_c, freeze_thaw_cycle,
    soil_moisture_m3m3}} for every date actually present in the file --
    `soil_moisture_m3m3` is a real daily mean of `swvl1` (volumetric soil
    water, layer 1) across the day's 4 real samples, None for any file
    fetched before this variable was added to the request (real absence,
    not fabricated -- the on-disk cache is stable per (grid cell, month),
    so an already-cached file from before this change won't retroactively
    have it until re-fetched)."""
    with h5py.File(nc_path, "r") as f:
        lats = f["latitude"][:]
        lons = f["longitude"][:]
        lat_idx = int(np.argmin(np.abs(lats - lat)))
        lon_idx = int(np.argmin(np.abs(lons - lon)))
        t2m_k = f["t2m"][:, lat_idx, lon_idx]
        valid_time_s = f["valid_time"][:]
        swvl1 = f["swvl1"][:, lat_idx, lon_idx] if "swvl1" in f else None

    by_date: dict[date, list[float]] = {}
    by_date_moisture: dict[date, list[float]] = {}
    for i, (t_s, k) in enumerate(zip(valid_time_s, t2m_k)):
        day = datetime.fromtimestamp(int(t_s), tz=timezone.utc).date()
        if np.isfinite(k):
            by_date.setdefault(day, []).append(float(k) - KELVIN_OFFSET)
        if swvl1 is not None and np.isfinite(swvl1[i]):
            by_date_moisture.setdefault(day, []).append(float(swvl1[i]))

    result: dict[date, dict] = {}
    for day, values_c in by_date.items():
        tmin, tmax = min(values_c), max(values_c)
        moisture_values = by_date_moisture.get(day)
        result[day] = {
            "mean_c": sum(values_c) / len(values_c),
            "min_c": tmin,
            "max_c": tmax,
            "freeze_thaw_cycle": tmin < 0.0 < tmax,
            "soil_moisture_m3m3": sum(moisture_values) / len(moisture_values) if moisture_values else None,
        }
    return result


def _extract_daily_temperature_c(nc_path: Path, lat: float, lon: float) -> dict:
    with h5py.File(nc_path, "r") as f:
        lats = f["latitude"][:]
        lons = f["longitude"][:]
        lat_idx = int(np.argmin(np.abs(lats - lat)))
        lon_idx = int(np.argmin(np.abs(lons - lon)))
        t2m_k = f["t2m"][:, lat_idx, lon_idx]

    values_c = [float(v) - KELVIN_OFFSET for v in t2m_k if np.isfinite(v)]
    if not values_c:
        return {"mean_c": None, "min_c": None, "max_c": None, "freeze_thaw_cycle": None}

    tmin, tmax = min(values_c), max(values_c)
    return {
        "mean_c": sum(values_c) / len(values_c),
        "min_c": tmin,
        "max_c": tmax,
        "freeze_thaw_cycle": tmin < 0.0 < tmax,
    }


async def ingest_era5_for_aoi(db: AsyncSession, aoi: AOI) -> dict:
    settings = get_settings()
    lat, lon = aoi_representative_point(aoi)
    grid_lat, grid_lon = _grid_cell(lat, lon)

    now = datetime.now(timezone.utc)
    new_observations = 0
    days_checked = 0
    errors: list[str] = []

    for offset in range(LATENCY_DAYS, LATENCY_DAYS + LOOKBACK_DAYS):
        day = (now - timedelta(days=offset)).replace(hour=0, minute=0, second=0, microsecond=0)
        existing = await db.execute(
            select(WeatherObservation).where(
                WeatherObservation.aoi_id == aoi.id,
                WeatherObservation.source == SOURCE,
                WeatherObservation.observed_at == day,
            )
        )
        if existing.scalar_one_or_none() is not None:
            continue

        days_checked += 1
        out_path = (
            Path(settings.data_dir) / "_era5_cache" / "raw" / f"{grid_lat}_{grid_lon}_{day.date()}.nc"
        )
        try:
            if not out_path.exists():
                await asyncio.to_thread(_fetch_era5_day, grid_lat, grid_lon, day, out_path)
        except Exception as exc:  # noqa: BLE001 -- surfaced in results, not silently swallowed
            errors.append(f"{day.date()}: {exc}")
            continue

        stats = _extract_daily_temperature_c(out_path, lat, lon)
        db.add(
            WeatherObservation(
                aoi_id=aoi.id,
                source=SOURCE,
                observed_at=day,
                temperature_c=stats["mean_c"],
                raw={
                    "min_c": stats["min_c"],
                    "max_c": stats["max_c"],
                    "freeze_thaw_cycle": stats["freeze_thaw_cycle"],
                    "sample_times_utc": SAMPLE_TIMES,
                },
            )
        )
        new_observations += 1

    await db.commit()
    return {
        "new_observations": new_observations,
        "days_checked": days_checked,
        "errors": errors,
    }


async def ingest_era5_for_all_active_aois() -> dict[str, dict]:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        return await run_for_active_aois(db, "era5", ingest_era5_for_aoi)


async def poll_era5(ctx) -> dict[str, dict]:
    return await ingest_era5_for_all_active_aois()
