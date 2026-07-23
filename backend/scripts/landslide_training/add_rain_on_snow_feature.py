#!/usr/bin/env python
"""Adds the snowmelt / rain-on-snow candidate feature to an existing patched
rows file, so `feature_combination_search.py` / `fit_model.py` can decide
whether it earns a calibrated weight (the promotion path for the live
`rain_on_snow_score` signal -- see landslide_hazard_engine/snowmelt.py).

Historical reconstruction, consistent with the live forecast path's physics:
the live path uses Open-Meteo's forecast `freezing_level_height`; past events
predate that variable being captured, so the freezing level is reconstructed
from the same real Open-Meteo *Archive* (ERA5) daily mean temperature the
thaw-depth feature already uses -- FL = grid_elevation + T_mean / LAPSE, which
inverts exactly `snowmelt.segment_air_temperature_c`, so evaluating it at the
true point elevation reproduces the same elevation correction the forecast
path makes. Precip is the archive `precipitation_sum` (same endpoint as
backtest.py's `_historical_daily_precip_mm`).

True point elevation: preferred from each point's DEM `mean_elevation_m` when
a DB is reachable (matched by source-run AOI centroid, like
add_slope_stability_factor.py); otherwise from the real Open-Meteo Elevation
API (Copernicus GLO-90) per point -- so the script runs standalone against
just the rows file + network, no DB required. Grid-elevation fallback (which
zeroes the sub-grid correction) only when neither is available -- a disclosed
degradation, never a fabricated value.

Fetches run concurrently (bounded semaphore). Run in-container with a DB, or
standalone: `python scripts/landslide_training/add_rain_on_snow_feature.py
--rows-path scripts/landslide_training/output/<rows>.json`."""

import argparse
import asyncio
import json
import logging
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import httpx

from app.config import get_settings
from app.plugins.landslide_hazard_engine.snowmelt import (
    LAPSE_RATE_C_PER_M,
    SnowSample,
    compute_snowmelt,
)

logger = logging.getLogger("add_rain_on_snow_feature")

LEADIN_DAYS = 30          # antecedent daily window ending at the event
ARCHIVE_ATTEMPTS = 4
CONCURRENCY = 8           # bounded parallel fetches -- polite to Open-Meteo, still ~10x faster than serial
ELEVATION_API = "https://api.open-meteo.com/v1/elevation"


def _infer_source_run_id(rows_path: Path) -> str:
    m = re.match(r"^(.+?)_rows", rows_path.stem)
    return m.group(1) if m else rows_path.stem


def _reference_date(row: dict) -> datetime | None:
    raw = row.get("reference_date") or row.get("event_date")
    if not raw:
        return None
    dt = datetime.fromisoformat(raw)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


async def _get_json(client: httpx.AsyncClient, url: str, params: dict) -> dict | None:
    last_exc: Exception | None = None
    for _ in range(ARCHIVE_ATTEMPTS):
        try:
            resp = await client.get(url, params=params, timeout=30)
            resp.raise_for_status()
            return resp.json()
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.HTTPStatusError) as exc:
            last_exc = exc
            await asyncio.sleep(1.0)
            continue
    logger.warning("giving up on %s after %d attempts: %s", url, ARCHIVE_ATTEMPTS, last_exc)
    return None


def _build_samples(archive: dict, grid_elevation_m: float) -> list[SnowSample]:
    daily = archive.get("daily", {})
    times = daily.get("time") or []
    precip = daily.get("precipitation_sum") or []
    temp = daily.get("temperature_2m_mean") or []
    samples: list[SnowSample] = []
    for t, p, tm in zip(times, precip, temp):
        if p is None or tm is None:
            continue
        freezing_level_m = grid_elevation_m + tm / LAPSE_RATE_C_PER_M
        samples.append(
            SnowSample(
                valid_at=datetime.fromisoformat(t).replace(tzinfo=timezone.utc),
                precipitation_mm=p, freezing_level_m=freezing_level_m, dt_hours=24.0,
            )
        )
    return samples


async def _process_row(
    client: httpx.AsyncClient, sem: asyncio.Semaphore, row: dict,
    dem_elevation_m: float | None, archive_url: str,
) -> str:
    async with sem:
        ref = _reference_date(row)
        if ref is None:
            row["rain_on_snow_score"] = None
            row["_rain_on_snow_source"] = "no_reference_date"
            return "no_date"

        start = (ref - timedelta(days=LEADIN_DAYS)).date().isoformat()
        archive = await _get_json(client, archive_url, {
            "latitude": row["lat"], "longitude": row["lon"],
            "start_date": start, "end_date": ref.date().isoformat(),
            "daily": "precipitation_sum,temperature_2m_mean", "timezone": "UTC",
        })
        if archive is None:
            row["rain_on_snow_score"] = None
            row["_rain_on_snow_source"] = "no_archive_data"
            return "no_data"

        grid_elevation_m = archive.get("elevation")
        segment_elevation_m = dem_elevation_m
        source = "dem_mean_elevation"
        if segment_elevation_m is None:
            elev = await _get_json(client, ELEVATION_API, {"latitude": row["lat"], "longitude": row["lon"]})
            vals = (elev or {}).get("elevation")
            if vals:
                segment_elevation_m = vals[0]
                source = "open_meteo_elevation_api"
        if segment_elevation_m is None:
            segment_elevation_m = grid_elevation_m
            source = "grid_elevation_fallback"
        if grid_elevation_m is None or segment_elevation_m is None:
            row["rain_on_snow_score"] = None
            row["_rain_on_snow_source"] = "no_elevation"
            return "no_data"

        result = compute_snowmelt(_build_samples(archive, grid_elevation_m), elevation_m=segment_elevation_m)
        row["rain_on_snow_score"] = result.rain_on_snow_score
        row["rain_on_snow_peak_liquid_mm"] = result.peak_daily_liquid_input_mm
        row["rain_on_snow_peak_melt_mm"] = result.peak_daily_melt_mm
        row["rain_on_snow_event"] = result.rain_on_snow_event
        row["_rain_on_snow_source"] = source
        logger.info(
            "%s: score=%s peak_liquid=%.1fmm ros=%s (%s)",
            row["point_id"], result.rain_on_snow_score,
            result.peak_daily_liquid_input_mm, result.rain_on_snow_event, source,
        )
        return "computed" if result.rain_on_snow_score is not None else "no_data"


async def _dem_elevation_map(source_run_id: str) -> dict:
    """Best-effort DEM elevations by (lat, lon) from a reachable DB; empty on
    any failure so the caller falls back to the Elevation API."""
    try:
        from geoalchemy2.shape import to_shape
        from sqlalchemy import select

        from app.db.models.aoi import AOI
        from app.db.models.metrics import TerrainMetric
        from app.db.session import get_sessionmaker

        sessionmaker = get_sessionmaker()
        out: dict = {}
        async with sessionmaker() as db:
            aoi_rows = (
                await db.execute(select(AOI.id, AOI.centroid).where(AOI.code.like(f"training_{source_run_id}_%")))
            ).all()
            for aoi_id, centroid_wkb in aoi_rows:
                if centroid_wkb is None:
                    continue
                pt = to_shape(centroid_wkb)
                tm = (
                    await db.execute(
                        select(TerrainMetric.mean_elevation_m)
                        .where(TerrainMetric.aoi_id == aoi_id)
                        .order_by(TerrainMetric.computed_at.desc()).limit(1)
                    )
                ).scalar_one_or_none()
                if tm is not None:
                    out[(round(pt.y, 8), round(pt.x, 8))] = tm
        logger.info("DB reachable: %d DEM elevations loaded", len(out))
        return out
    except Exception as exc:  # noqa: BLE001 -- standalone mode: no DB is expected, fall back to the Elevation API
        logger.info("no DB elevations (%s) -- using Open-Meteo Elevation API per point", type(exc).__name__)
        return {}


async def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rows-path", type=Path, required=True)
    p.add_argument("--source-run-id", default=None)
    p.add_argument("--output-path", type=Path, default=None)
    args = p.parse_args()

    source_run_id = args.source_run_id or _infer_source_run_id(args.rows_path)
    output_path = args.output_path or args.rows_path.with_name(f"{args.rows_path.stem}_rain_on_snow.json")
    rows = json.loads(args.rows_path.read_text(encoding="utf-8"))
    archive_url = get_settings().open_meteo_archive_url

    dem_by_latlon = await _dem_elevation_map(source_run_id)
    sem = asyncio.Semaphore(CONCURRENCY)
    async with httpx.AsyncClient() as client:
        tasks = [
            _process_row(client, sem, row, dem_by_latlon.get((round(row["lat"], 8), round(row["lon"], 8))), archive_url)
            for row in rows
        ]
        outcomes = await asyncio.gather(*tasks)

    output_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    n_ok = sum(o == "computed" for o in outcomes)
    logger.info("wrote %s -- %d/%d computed", output_path, n_ok, len(rows))


if __name__ == "__main__":
    asyncio.run(main())
