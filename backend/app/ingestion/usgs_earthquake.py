"""USGS Earthquake adapter — free, no API key required. Queries the FDSN event
feed for seismic activity within a configured radius of an AOI, upserts new
events, computes AOI relevance (distance), and publishes seismic.event.detected
for genuinely new events (never re-alerts on events already seen)."""

import math
from datetime import datetime, timedelta, timezone

import httpx
from geoalchemy2.shape import from_shape
from pyproj import Geod
from shapely.geometry import Point
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import aoi_representative_point
from app.db.models.aoi import AOI
from app.db.models.seismic import SeismicAOIRelevance, SeismicEvent
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.types import EventPayload, EventType
from app.ingestion.common import active_aois_for_source, run_for_active_aois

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


async def fetch_earthquakes_window(
    lat: float, lon: float, *, radius_km: float, min_magnitude: float, start: datetime, end: datetime
) -> dict:
    """Same real FDSN query as `fetch_earthquakes`, but bracketed by an explicit
    [start, end) window instead of "lookback_days from now" -- for reconstructing
    real seismic activity around an arbitrary past date (e.g. a historical
    landslide event), not the live rolling-window cron path. USGS's own FDSN
    event API genuinely supports `starttime`/`endtime` together; this isn't a
    new data source, just the existing one queried for a different window."""
    settings = get_settings()
    params = {
        "format": "geojson",
        "latitude": lat,
        "longitude": lon,
        "maxradiuskm": radius_km,
        "minmagnitude": min_magnitude,
        "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
        "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
        "orderby": "time",
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(settings.usgs_earthquake_url, params=params)
        resp.raise_for_status()
        return resp.json()


async def fetch_earthquakes_bbox(
    min_lat: float, max_lat: float, min_lon: float, max_lon: float,
    *, min_magnitude: float, lookback_days: int = 30,
) -> dict:
    """One rectangular FDSN query covering a whole corridor's union of search
    circles -- so 100+ segments in the same ~150km region cost ONE query
    instead of 100+ overlapping radius queries. Each segment then filters this
    shared result to its own radius/magnitude locally (ingest_..._for_aoi)."""
    settings = get_settings()
    start_time = (datetime.now(timezone.utc) - timedelta(days=lookback_days)).strftime("%Y-%m-%dT%H:%M:%S")
    params = {
        "format": "geojson",
        "minlatitude": min_lat, "maxlatitude": max_lat,
        "minlongitude": min_lon, "maxlongitude": max_lon,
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


async def ingest_usgs_earthquakes_for_aoi(db: AsyncSession, aoi: AOI, raw: dict | None = None) -> dict:
    seismic_cfg = aoi.config_snapshot["data_sources"]["usgs_earthquake"]
    lat, lon = aoi_representative_point(aoi)

    # `raw` supplied = the corridor-wide shared query result; fall back to a
    # per-AOI radius query when called standalone. Either way we filter to this
    # AOI's own radius + magnitude below, so a shared (wider) result is scoped
    # down identically to what a dedicated per-AOI query would have returned.
    if raw is None:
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

        # Scope the shared result to this AOI's own circle + magnitude floor.
        if props["mag"] is None or props["mag"] < seismic_cfg["min_magnitude"]:
            continue
        if _distance_km(lat, lon, lat_e, lon_e) > seismic_cfg["search_radius_km"]:
            continue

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
    """Entry point shared by the arq cron job and the admin run-now endpoint.
    Fetches the whole corridor's seismicity in ONE rectangular query, then
    hands that shared result to each segment (filtered to its own radius) with
    per-segment failure isolation."""
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aois = await active_aois_for_source(db, "usgs_earthquake")
        if not aois:
            return {}
        points = [aoi_representative_point(aoi) for aoi in aois]
        cfgs = [aoi.config_snapshot["data_sources"]["usgs_earthquake"] for aoi in aois]
        min_mag = min(c["min_magnitude"] for c in cfgs)
        max_radius = max(c["search_radius_km"] for c in cfgs)
        lats = [p[0] for p in points]
        lons = [p[1] for p in points]
        mean_lat = sum(lats) / len(lats)
        # Expand the point bbox by the largest search radius so no segment's
        # circle is clipped (deg per km: ~1/111 lat; lon scaled by cos(lat)).
        lat_margin = max_radius / 111.0
        lon_margin = max_radius / (111.0 * max(0.15, math.cos(math.radians(mean_lat))))
        raw = await fetch_earthquakes_bbox(
            min(lats) - lat_margin, max(lats) + lat_margin,
            min(lons) - lon_margin, max(lons) + lon_margin,
            min_magnitude=min_mag,
        )
        return await run_for_active_aois(
            db, "usgs_earthquake", lambda db, aoi: ingest_usgs_earthquakes_for_aoi(db, aoi, raw=raw)
        )


async def poll_usgs_earthquakes(ctx) -> dict[str, dict]:
    return await ingest_usgs_earthquakes_for_all_active_aois()
