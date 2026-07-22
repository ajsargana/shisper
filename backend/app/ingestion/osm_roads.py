"""Real OSM road geometry for a corridor, via the same Overpass API pattern
already used by osm_rivers.py/osm_infrastructure.py -- fetched once per
corridor, not per segment. This is genuinely new ingestion, not an extension
of osm_infrastructure.py: that module's Overpass query has no `highway`
clause and its InfrastructureObject.object_type CHECK constraint doesn't
include "road" -- roads were never ingested by this codebase before.

Road proximity is a disclosed-low-signal factor for corridor segments
themselves (every segment centers on the road it monitors, so distance is
near-constant there) -- see landslide_hazard_engine/service.py's
`_distance_to_nearest_road_km`. It earns real discriminative power only for
the regional training points used in offline weight calibration
(scripts/landslide_training/), where distance-to-road genuinely varies."""

from datetime import datetime, timezone

from geoalchemy2.shape import from_shape
from shapely.geometry import LineString
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.corridor_loader import _post_with_retry
from app.db.models.corridor import Corridor
from app.db.models.road_features import ROAD_HIGHWAY_CLASSES, RoadFeature
from app.db.session import get_sessionmaker
from app.ingestion.osm_rivers import _corridor_bbox

HIGHWAY_CLASS_PATTERN = "^(" + "|".join(ROAD_HIGHWAY_CLASSES) + ")$"


async def _fetch_highways(bbox: tuple[float, float, float, float]) -> list[dict]:
    min_lon, min_lat, max_lon, max_lat = bbox
    query = f"""
[out:json][timeout:120];
way["highway"~"{HIGHWAY_CLASS_PATTERN}"]({min_lat},{min_lon},{max_lat},{max_lon});
out geom;
""".strip()
    settings = get_settings()
    resp = await _post_with_retry(settings.overpass_api_url, {"data": query})
    body = resp.json()
    if body.get("remark"):
        raise ValueError(f"Overpass returned a partial/incomplete result: {body['remark']}")
    return [el for el in body.get("elements", []) if el["type"] == "way" and el.get("geometry")]


async def fetch_roads_for_corridor(db: AsyncSession, corridor: Corridor, bbox: tuple[float, float, float, float] | None = None) -> dict:
    """`bbox` is normally derived from the corridor's own segments (via
    `_corridor_bbox`), but callers provisioning a pseudo-corridor for offline
    training over a wider regional bbox (no real segments to derive one from)
    can pass it explicitly instead."""
    if bbox is None:
        bbox = await _corridor_bbox(db, corridor)
    ways = await _fetch_highways(bbox)

    now = datetime.now(timezone.utc)
    new_count = 0
    updated_count = 0

    for way in ways:
        coords = [(node["lon"], node["lat"]) for node in way["geometry"]]
        if len(coords) < 2:
            continue
        line = LineString(coords)
        tags = way.get("tags", {})

        existing = (
            await db.execute(select(RoadFeature).where(RoadFeature.osm_way_id == way["id"]))
        ).scalar_one_or_none()

        if existing is None:
            db.add(
                RoadFeature(
                    corridor_id=corridor.id,
                    osm_way_id=way["id"],
                    highway_class=tags.get("highway", "unclassified"),
                    name=tags.get("name"),
                    geom=from_shape(line, srid=4326),
                    source="osm_overpass",
                    fetched_at=now,
                )
            )
            new_count += 1
        else:
            existing.geom = from_shape(line, srid=4326)
            existing.fetched_at = now
            updated_count += 1

    await db.commit()
    return {"new_road_features": new_count, "updated_road_features": updated_count, "total_ways_found": len(ways)}


async def fetch_roads_for_corridor_code(code: str) -> dict:
    """Entry point for the admin trigger -- looks up the already-loaded
    Corridor row by code (run /admin/corridors/reload first)."""
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == code))).scalar_one_or_none()
        if corridor is None:
            raise ValueError(f"corridor '{code}' not found -- run /admin/corridors/reload first")
        return await fetch_roads_for_corridor(db, corridor)
