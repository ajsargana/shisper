"""USGS Earthquake adapter — free, no API key required. Queries the FDSN event
feed for seismic activity within a configured radius of an AOI, upserts new
events, computes AOI relevance (distance), and publishes seismic.event.detected
for genuinely new events (never re-alerts on events already seen)."""

from datetime import datetime, timedelta, timezone

import httpx
from geoalchemy2.shape import from_shape
from pyproj import Geod
from shapely.geometry import Point
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.seismic import SeismicAOIRelevance, SeismicEvent
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.types import EventPayload, EventType
from app.ingestion.common import active_aois_for_source

_GEOD = Geod(ellps="WGS84")


async def fetch_earthquakes(
    lat: float, lon: float, *, radius_km: float, min_magnitude: float, lookback_days: int = 30
) -> dict:
    settings = get_settings()
    start_time = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%dT%H:%M:%S")
    params = {
        "format": "geojson",
        "latitude": lat,
        "longitude": lon,
        "maxradiuskm": radius_km,
        "minmagnitude": min_magnitude,
        "starttime": start_time,
        "orderby": "time",
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(settings.usgs_earthquake_url, params=params)
        resp.raise_for_status()
        return resp.json()


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    _, _, distance_m = _GEOD.inv(lon1, lat1, lon2, lat2)
    return distance_m / 1000.0


def _seed_point(aoi: AOI) -> tuple[float, float]:
    seed = aoi.config_snapshot["lake_seed_point"]
    return seed["lat"], seed["lon"]


async def ingest_usgs_earthquakes_for_aoi(db: AsyncSession, aoi: AOI) -> dict:
    seismic_cfg = aoi.config_snapshot["data_sources"]["usgs_earthquake"]
    lat, lon = _seed_point(aoi)

    raw = await fetch_earthquakes(
        lat, lon,
        radius_km=seismic_cfg["search_radius_km"],
        min_magnitude=seismic_cfg["min_magnitude"],
    )

    new_events = 0
    for feature in raw.get("features", []):
        usgs_id = feature["id"]
        props = feature["properties"]
        lon_e, lat_e, depth_km = feature["geometry"]["coordinates"]

        existing = await db.execute(select(SeismicEvent).where(SeismicEvent.usgs_id == usgs_id))
        event = existing.scalar_one_or_none()
        is_new = event is None

        if is_new:
            event = SeismicEvent(
                source="usgs",
                usgs_id=usgs_id,
                occurred_at=datetime.fromtimestamp(props["time"] / 1000, tz=timezone.utc),
                magnitude=props["mag"],
                depth_km=depth_km,
                location=from_shape(Point(lon_e, lat_e), srid=4326),
                place=props.get("place"),
                raw=props,
            )
            db.add(event)
            await db.flush()
            new_events += 1

        relevance_existing = await db.execute(
            select(SeismicAOIRelevance).where(
                SeismicAOIRelevance.seismic_event_id == event.id,
                SeismicAOIRelevance.aoi_id == aoi.id,
            )
        )
        if relevance_existing.scalar_one_or_none() is None:
            distance_km = _distance_km(lat, lon, lat_e, lon_e)
            db.add(SeismicAOIRelevance(seismic_event_id=event.id, aoi_id=aoi.id, distance_km=distance_km))

        if is_new:
            await db.commit()
            await publish_event(
                db, EventType.SEISMIC_EVENT_DETECTED,
                EventPayload(
                    aoi_id=aoi.id,
                    occurred_at=event.occurred_at,
                    data={
                        "usgs_id": usgs_id,
                        "magnitude": event.magnitude,
                        "place": event.place,
                        "distance_km": _distance_km(lat, lon, lat_e, lon_e),
                    },
                ),
            )

    await db.commit()
    return {"new_events": new_events, "total_features": len(raw.get("features", []))}


async def ingest_usgs_earthquakes_for_all_active_aois() -> dict[str, dict]:
    """Entry point shared by the arq cron job and the admin run-now endpoint."""
    sessionmaker = get_sessionmaker()
    results: dict[str, dict] = {}
    async with sessionmaker() as db:
        for aoi in await active_aois_for_source(db, "usgs_earthquake"):
            results[aoi.code] = await ingest_usgs_earthquakes_for_aoi(db, aoi)
    return results


async def poll_usgs_earthquakes(ctx) -> dict[str, dict]:
    return await ingest_usgs_earthquakes_for_all_active_aois()
