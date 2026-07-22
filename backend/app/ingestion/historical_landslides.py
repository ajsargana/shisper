"""Real historical landslide/rockfall events near a corridor, from NASA's
Cooperative Open Online Landslide Repository (COOLR) -- a free, public,
no-auth REST feature service hosting the Global Landslide Catalog (media/
citizen-report-derived). Live-verified for this exact corridor: the curated
"Events" layer has zero records in the Thakot-Dasu bbox, but the "Reports"
layer (raw GLC-imported reports) has real, dated, geolocated entries
directly on this stretch of the KKH -- including one at Dasu itself
(2013-01-12, 1 fatality, KKH blocked) and several more between Jijal and
upper Kohistan. Each record's own `location_accuracy_km` (COOLR's
`location_accuracy` field, e.g. "5km") is stored as-is rather than treated
as a precise point -- these are real historical reports geocoded to the
nearest named place, not surveyed landslide-scar boundaries."""

import re
from datetime import datetime, timezone

import httpx
from geoalchemy2.shape import from_shape
from shapely.geometry import Point
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.corridor import Corridor
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.session import get_sessionmaker
from app.ingestion.osm_infrastructure import _nearest_segment_lookup
from app.ingestion.osm_rivers import _corridor_bbox

COOLR_REPORTS_URL = (
    "https://gis.earthdata.nasa.gov/gis05/rest/services/Landslides/COOLR_Reports_Points/MapServer/0/query"
)
SOURCE = "nasa_glc_coolr"
_ACCURACY_KM_RE = re.compile(r"([\d.]+)\s*km", re.IGNORECASE)


def parse_location_accuracy_km(raw: str | None) -> float | None:
    """"5km" -> 5.0, "unknown"/None/"" -> None."""
    if not raw:
        return None
    match = _ACCURACY_KM_RE.search(raw)
    return float(match.group(1)) if match else None


def parse_epoch_ms(epoch_ms: int | float | None) -> datetime | None:
    if epoch_ms is None:
        return None
    return datetime.fromtimestamp(epoch_ms / 1000.0, tz=timezone.utc)


COOLR_FETCH_ATTEMPTS = 4
COOLR_FETCH_TIMEOUT_S = 90.0
# Live-verified: this ArcGIS FeatureService is genuinely slow -- ~60-150s
# round trip observed even for a near-empty response, regardless of bbox
# size, not a payload-size effect. Also live-verified returning a real
# server-side `{"error": {"code": 503, "message": "Wait timeout for the
# request exceeded."}}` body with a 200 HTTP status under its own load --
# ArcGIS's queue timing out, not a client-side network problem, so it's
# retried the same as a transport-level timeout rather than treated as a
# permanent failure. Same "one flaky call shouldn't fail the whole fetch"
# resilience already used for the Open-Meteo Archive calls in backtest.py.


async def _fetch_coolr_reports(bbox: tuple[float, float, float, float]) -> list[dict]:
    min_lon, min_lat, max_lon, max_lat = bbox
    params = {
        "geometry": f"{min_lon},{min_lat},{max_lon},{max_lat}",
        "geometryType": "esriGeometryEnvelope",
        "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*",
        "f": "json",
    }
    last_exc: Exception | None = None
    for attempt in range(COOLR_FETCH_ATTEMPTS):
        try:
            async with httpx.AsyncClient(timeout=COOLR_FETCH_TIMEOUT_S) as client:
                resp = await client.get(COOLR_REPORTS_URL, params=params)
            resp.raise_for_status()
            body = resp.json()
            if "error" in body:
                last_exc = ValueError(f"COOLR query failed: {body['error']}")
                continue
            break
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
            last_exc = exc
            continue
    else:
        raise last_exc
    return body.get("features", [])


async def fetch_historical_landslides_for_corridor(db: AsyncSession, corridor: Corridor) -> dict:
    bbox = await _corridor_bbox(db, corridor)
    features = await _fetch_coolr_reports(bbox)
    crs_projected = corridor.config_snapshot.get("crs_projected", "EPSG:32643")
    nearest_segment, to_projected = await _nearest_segment_lookup(db, corridor, crs_projected)

    now = datetime.now(timezone.utc)
    new_count = 0
    updated_count = 0

    for feature in features:
        attrs = feature["attributes"]
        geometry = feature["geometry"]
        source_event_id = str(attrs["event_id"])
        point = Point(geometry["x"], geometry["y"])
        point_proj = Point(*to_projected.transform(geometry["x"], geometry["y"]))
        nearest_aoi_id, distance_m = nearest_segment(point_proj)

        fields = dict(
            title=attrs.get("event_title"),
            description=attrs.get("event_description"),
            location_description=attrs.get("location_description"),
            location_accuracy_km=parse_location_accuracy_km(attrs.get("location_accuracy")),
            category=attrs.get("landslide_category"),
            trigger=attrs.get("landslide_trigger"),
            size=attrs.get("landslide_size"),
            setting=attrs.get("landslide_setting"),
            fatality_count=attrs.get("fatality_count"),
            injury_count=attrs.get("injury_count"),
            event_date=parse_epoch_ms(attrs.get("event_date")),
            source_link=attrs.get("source_link"),
        )

        existing = (
            await db.execute(
                select(HistoricalLandslideEvent).where(
                    HistoricalLandslideEvent.source == SOURCE,
                    HistoricalLandslideEvent.source_event_id == source_event_id,
                )
            )
        ).scalar_one_or_none()

        if existing is None:
            db.add(
                HistoricalLandslideEvent(
                    corridor_id=corridor.id,
                    nearest_segment_aoi_id=nearest_aoi_id,
                    distance_to_nearest_segment_m=distance_m,
                    source=SOURCE,
                    source_event_id=source_event_id,
                    geom=from_shape(point, srid=4326),
                    fetched_at=now,
                    **fields,
                )
            )
            new_count += 1
        else:
            for key, value in fields.items():
                setattr(existing, key, value)
            existing.nearest_segment_aoi_id = nearest_aoi_id
            existing.distance_to_nearest_segment_m = distance_m
            existing.geom = from_shape(point, srid=4326)
            existing.fetched_at = now
            updated_count += 1

    await db.commit()
    return {
        "new_historical_events": new_count,
        "updated_historical_events": updated_count,
        "total_features_found": len(features),
    }


async def fetch_historical_landslides_for_corridor_code(code: str) -> dict:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == code))).scalar_one_or_none()
        if corridor is None:
            raise ValueError(f"corridor '{code}' not found -- run /admin/corridors/reload first")
        return await fetch_historical_landslides_for_corridor(db, corridor)
