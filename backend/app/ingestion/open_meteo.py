"""Open-Meteo adapter — free, no API key required. Primary weather source for v1:
pulls hourly temperature/precipitation/rain/snowfall/humidity/wind/solar radiation
for an AOI's seed point, splitting the response into past (weather_observations)
and future (weather_forecasts) rows relative to the moment of the call."""

import logging
from datetime import datetime, timezone

import httpx
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import aoi_representative_point
from app.db.models.aoi import AOI
from app.db.models.weather import WeatherForecast, WeatherObservation
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.types import EventPayload, EventType
from app.ingestion.common import active_aois_for_source, raise_if_all_failed

logger = logging.getLogger(__name__)

# Open-Meteo accepts comma-separated latitude/longitude lists and returns one
# result object per location, so all of a corridor's distinct grid cells are
# fetched in a single request. Chunked well under the API's per-call location
# cap so a large multi-corridor deployment still needs only a few calls.
_MAX_LOCATIONS_PER_CALL = 100

HOURLY_VARS = (
    "temperature_2m,precipitation,precipitation_probability,rain,snowfall,"
    "relative_humidity_2m,wind_speed_10m,shortwave_radiation,et0_fao_evapotranspiration,"
    # Not yet consumed by any hazard-engine factor (gather_factors_forecast's
    # docstring still only substitutes rainfall_7d/monthly_rainfall_anomaly),
    # but real, directly relevant signal for the soil_moisture and
    # freeze_thaw_frequency factors -- captured into `raw` now so it's on
    # disk and ready whenever that forecast wiring happens, instead of
    # needing a second backfill later.
    "soil_moisture_0_to_1cm,soil_moisture_1_to_3cm,soil_moisture_3_to_9cm,"
    "soil_moisture_9_to_27cm,freezing_level_height"
)

# past_days=7 (not 2): each hourly call re-fetches a full week of observations
# so that if a segment's ingestion was interrupted for days (e.g. a network
# blip aborting the batch before it reached the upper corridor), the gap
# self-heals on the next successful run instead of leaving a permanent hole
# in the 7-day rainfall accumulation. Already-stored hours are deduped, so
# the extra window is cheap.
_PAST_DAYS = 7

_HTTP_TIMEOUT = httpx.Timeout(40.0, connect=10.0)


async def fetch_forecast(lat: float, lon: float, *, past_days: int = _PAST_DAYS, forecast_days: int = 7) -> dict:
    """Single-location fetch (kept for callers/tests that want one point)."""
    results = await fetch_forecast_multi([(lat, lon)], past_days=past_days, forecast_days=forecast_days)
    return results[0]


async def fetch_forecast_multi(
    points: list[tuple[float, float]], *, past_days: int = _PAST_DAYS, forecast_days: int = 7
) -> list[dict]:
    """Fetches every point in `points` and returns one raw result per point, in
    the same order. Uses Open-Meteo's multi-location call so N distinct grid
    cells cost one request (chunked under the per-call cap) instead of N."""
    settings = get_settings()
    out: list[dict] = []
    for start in range(0, len(points), _MAX_LOCATIONS_PER_CALL):
        chunk = points[start : start + _MAX_LOCATIONS_PER_CALL]
        params = {
            "latitude": ",".join(str(lat) for lat, _ in chunk),
            "longitude": ",".join(str(lon) for _, lon in chunk),
            "hourly": HOURLY_VARS,
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": "UTC",
        }
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT) as client:
            resp = await client.get(settings.open_meteo_forecast_url, params=params)
            resp.raise_for_status()
            data = resp.json()
        # The API returns a bare object for a single location, a list for many.
        out.extend(data if isinstance(data, list) else [data])
    return out


EXTRA_RAW_VARS = (
    "soil_moisture_0_to_1cm", "soil_moisture_1_to_3cm",
    "soil_moisture_3_to_9cm", "soil_moisture_9_to_27cm", "freezing_level_height",
)


def _row_from_hourly(hourly: dict, index: int) -> dict:
    def val(key: str) -> float | None:
        values = hourly.get(key)
        return values[index] if values else None

    return {
        "temperature_c": val("temperature_2m"),
        "precipitation_mm": val("precipitation"),
        # Forecast-only in practice (Open-Meteo returns null for past hours);
        # persisted onto WeatherForecast rows so the corridor rainfall
        # breakdown can show a per-day chance of rain.
        "precipitation_probability_pct": val("precipitation_probability"),
        "rain_mm": val("rain"),
        "snowfall_cm": val("snowfall"),
        "relative_humidity_pct": val("relative_humidity_2m"),
        "wind_speed_ms": val("wind_speed_10m"),
        "shortwave_radiation_wm2": val("shortwave_radiation"),
        "evapotranspiration_mm": val("et0_fao_evapotranspiration"),
    }


def _extra_raw(hourly: dict, index: int) -> dict:
    """EXTRA_RAW_VARS have no dedicated column yet -- stash them in `raw`
    rather than dropping them, so they're on disk once the engine is wired
    to consume them (see HOURLY_VARS)."""
    out = {}
    for key in EXTRA_RAW_VARS:
        values = hourly.get(key)
        if values is not None:
            out[key] = values[index]
    return out


async def ingest_open_meteo_for_aoi(db: AsyncSession, aoi: AOI) -> dict:
    """Fetch + persist for a single AOI (used by tests / one-off callers).
    The batch path fetches all distinct grid cells in one call and calls
    _persist_open_meteo directly."""
    lat, lon = aoi_representative_point(aoi)
    raw = await fetch_forecast(lat, lon)
    return await _persist_open_meteo(db, aoi, raw)


async def _persist_open_meteo(db: AsyncSession, aoi: AOI, raw: dict) -> dict:
    """Upserts via INSERT ... ON CONFLICT DO NOTHING rather than a
    select-then-add per hour: the old check-then-insert was racy under two
    overlapping runs (e.g. a slow upstream response pushing a run past arq's
    job timeout while its retry starts) -- both would pass the "not present
    yet" check for the same (aoi, hour) before either committed, and the
    loser's autoflush blew up with a UniqueViolationError that escaped the
    per-AOI try/except in the caller and killed the *entire* batch, silently
    starving every AOI queued after it of a WEATHER_FORECAST_INGESTED event.
    A single atomic bulk upsert has no such window: concurrent runs racing
    on the same rows just both succeed, second one a no-op."""
    hourly = raw.get("hourly", {})
    times = hourly.get("time", [])
    now = datetime.now(timezone.utc)
    issued_at = now

    obs_rows: list[dict] = []
    fc_rows: list[dict] = []

    for i, ts in enumerate(times):
        observed_or_valid_at = datetime.fromisoformat(ts).replace(tzinfo=timezone.utc)
        row = _row_from_hourly(hourly, i)
        # precipitation_probability is a forecast-only column (WeatherForecast);
        # WeatherObservation has no such field, so keep it out of the obs kwargs.
        precip_prob = row.pop("precipitation_probability_pct")
        extra_raw = _extra_raw(hourly, i)

        if observed_or_valid_at <= now:
            obs_rows.append({
                "aoi_id": aoi.id,
                "source": "open_meteo",
                "observed_at": observed_or_valid_at,
                "raw": {"hourly_index": i, "timestamp": ts, **extra_raw},
                **row,
            })
        else:
            fc_rows.append({
                "aoi_id": aoi.id,
                "source": "open_meteo",
                "forecast_issued_at": issued_at,
                "valid_at": observed_or_valid_at,
                "temperature_c": row["temperature_c"],
                "precipitation_mm": row["precipitation_mm"],
                "precipitation_probability_pct": precip_prob,
                "snowfall_cm": row["snowfall_cm"],
                "wind_speed_ms": row["wind_speed_ms"],
                "raw": {"hourly_index": i, "timestamp": ts, **extra_raw},
            })

    observations_added = 0
    forecasts_added = 0

    if obs_rows:
        stmt = pg_insert(WeatherObservation).values(obs_rows).on_conflict_do_nothing(
            index_elements=["aoi_id", "source", "observed_at"]
        ).returning(WeatherObservation.id)
        observations_added = len((await db.execute(stmt)).fetchall())

    if fc_rows:
        stmt = pg_insert(WeatherForecast).values(fc_rows).on_conflict_do_nothing(
            index_elements=["aoi_id", "source", "forecast_issued_at", "valid_at"]
        ).returning(WeatherForecast.id)
        forecasts_added = len((await db.execute(stmt)).fetchall())

    await db.commit()

    if observations_added:
        await publish_event(
            db, EventType.WEATHER_OBSERVATION_INGESTED,
            EventPayload(aoi_id=aoi.id, data={"count": observations_added}),
        )
    if forecasts_added:
        await publish_event(
            db, EventType.WEATHER_FORECAST_INGESTED,
            EventPayload(aoi_id=aoi.id, data={"count": forecasts_added}),
        )

    return {"observations_added": observations_added, "forecasts_added": forecasts_added}


async def ingest_open_meteo_for_all_active_aois() -> dict[str, dict]:
    """Entry point shared by the arq cron job and the admin run-now endpoint —
    both call this exact function so a manual trigger and a scheduled tick
    behave identically."""
    sessionmaker = get_sessionmaker()
    results: dict[str, dict] = {}
    async with sessionmaker() as db:
        aois = await active_aois_for_source(db, "open_meteo")
        if not aois:
            return results
        # Query each AOI at its EXACT representative point (dedup only identical
        # points), all in ONE multi-location call per 100 points -- so 100+
        # segments cost 1-2 requests instead of 100+, with zero loss of spatial
        # accuracy (no grid rounding: a rounded key can snap to a different
        # Open-Meteo cell than the real point, which in steep terrain is a
        # materially different forecast). Per-AOI persistence is isolated so one
        # bad AOI can't abort the batch (what previously froze the upper segs).
        point_to_aois: dict[tuple[float, float], list[AOI]] = {}
        for aoi in aois:
            point_to_aois.setdefault(aoi_representative_point(aoi), []).append(aoi)
        points = list(point_to_aois.keys())
        try:
            raws = await fetch_forecast_multi(points)
        except Exception as exc:  # noqa: BLE001 -- a fetch failure shouldn't 500 the poll
            logger.warning("open_meteo multi-location fetch failed (%s)", exc)
            return {aoi.code: {"error": f"{type(exc).__name__}: {exc}"} for aoi in aois}

        for point, raw in zip(points, raws):
            for aoi in point_to_aois[point]:
                try:
                    results[aoi.code] = await _persist_open_meteo(db, aoi, raw)
                except Exception as exc:  # noqa: BLE001 -- isolate per-AOI failures
                    logger.warning("open_meteo persist failed for %s (%s)", aoi.code, exc)
                    await db.rollback()
                    results[aoi.code] = {"error": f"{type(exc).__name__}: {exc}"}
    return results


async def poll_open_meteo(ctx) -> dict[str, dict]:
    results = await ingest_open_meteo_for_all_active_aois()
    # ingest_open_meteo_for_all_active_aois() swallows fetch failures into
    # per-AOI {"error": ...} dicts so the admin run-now endpoint doesn't 500
    # -- but that same swallowing left arq's cron with no way to tell a
    # whole-batch outage (e.g. a 503 from Open-Meteo) apart from a normal
    # run, so the failed tick was silently treated as a success: no retry,
    # no failure count, weather data going stale until the next hourly tick
    # with zero visibility. raise_if_all_failed surfaces that to arq.
    raise_if_all_failed("open_meteo", results)
    return results
