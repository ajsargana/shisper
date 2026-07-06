"""Open-Meteo adapter — free, no API key required. Primary weather source for v1:
pulls hourly temperature/precipitation/rain/snowfall/humidity/wind/solar radiation
for an AOI's seed point, splitting the response into past (weather_observations)
and future (weather_forecasts) rows relative to the moment of the call."""

from datetime import datetime, timezone

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.weather import WeatherForecast, WeatherObservation
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.types import EventPayload, EventType
from app.ingestion.common import active_aois_for_source

HOURLY_VARS = (
    "temperature_2m,precipitation,rain,snowfall,relative_humidity_2m,"
    "wind_speed_10m,shortwave_radiation"
)


async def fetch_forecast(lat: float, lon: float, *, past_days: int = 2, forecast_days: int = 7) -> dict:
    settings = get_settings()
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": HOURLY_VARS,
        "past_days": past_days,
        "forecast_days": forecast_days,
        "timezone": "UTC",
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(settings.open_meteo_forecast_url, params=params)
        resp.raise_for_status()
        return resp.json()


def _seed_point(aoi: AOI) -> tuple[float, float]:
    seed = aoi.config_snapshot["lake_seed_point"]
    return seed["lat"], seed["lon"]


def _row_from_hourly(hourly: dict, index: int) -> dict:
    def val(key: str) -> float | None:
        values = hourly.get(key)
        return values[index] if values else None

    return {
        "temperature_c": val("temperature_2m"),
        "precipitation_mm": val("precipitation"),
        "rain_mm": val("rain"),
        "snowfall_cm": val("snowfall"),
        "relative_humidity_pct": val("relative_humidity_2m"),
        "wind_speed_ms": val("wind_speed_10m"),
        "shortwave_radiation_wm2": val("shortwave_radiation"),
    }


async def ingest_open_meteo_for_aoi(db: AsyncSession, aoi: AOI) -> dict:
    lat, lon = _seed_point(aoi)
    raw = await fetch_forecast(lat, lon)
    hourly = raw.get("hourly", {})
    times = hourly.get("time", [])
    now = datetime.now(timezone.utc)
    issued_at = now

    observations_added = 0
    forecasts_added = 0

    for i, ts in enumerate(times):
        observed_or_valid_at = datetime.fromisoformat(ts).replace(tzinfo=timezone.utc)
        row = _row_from_hourly(hourly, i)

        if observed_or_valid_at <= now:
            existing = await db.execute(
                select(WeatherObservation).where(
                    WeatherObservation.aoi_id == aoi.id,
                    WeatherObservation.source == "open_meteo",
                    WeatherObservation.observed_at == observed_or_valid_at,
                )
            )
            if existing.scalar_one_or_none() is not None:
                continue
            db.add(
                WeatherObservation(
                    aoi_id=aoi.id,
                    source="open_meteo",
                    observed_at=observed_or_valid_at,
                    raw={"hourly_index": i, "timestamp": ts},
                    **row,
                )
            )
            observations_added += 1
        else:
            existing = await db.execute(
                select(WeatherForecast).where(
                    WeatherForecast.aoi_id == aoi.id,
                    WeatherForecast.source == "open_meteo",
                    WeatherForecast.forecast_issued_at == issued_at,
                    WeatherForecast.valid_at == observed_or_valid_at,
                )
            )
            if existing.scalar_one_or_none() is not None:
                continue
            db.add(
                WeatherForecast(
                    aoi_id=aoi.id,
                    source="open_meteo",
                    forecast_issued_at=issued_at,
                    valid_at=observed_or_valid_at,
                    temperature_c=row["temperature_c"],
                    precipitation_mm=row["precipitation_mm"],
                    precipitation_probability_pct=None,
                    snowfall_cm=row["snowfall_cm"],
                    wind_speed_ms=row["wind_speed_ms"],
                    raw={"hourly_index": i, "timestamp": ts},
                )
            )
            forecasts_added += 1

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
        for aoi in await active_aois_for_source(db, "open_meteo"):
            results[aoi.code] = await ingest_open_meteo_for_aoi(db, aoi)
    return results


async def poll_open_meteo(ctx) -> dict[str, dict]:
    return await ingest_open_meteo_for_all_active_aois()
