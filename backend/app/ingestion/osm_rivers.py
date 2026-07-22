"""Real OSM river/stream geometry for a corridor, via the same Overpass API
+ User-Agent pattern already verified working in core/corridor_loader.py.
Fetched once per corridor (rivers don't move), not per segment -- a corridor
this size shares the same river system (the Indus, in the Thakot-Dasu case)
across most of its segments.

Live-verified for this corridor: 630 real waterway elements (69 river ways,
561 stream ways) in the Thakot-Dasu bbox, dominated by the Indus River
(دریائے سندھ) itself -- expected, since this corridor is an Indus-valley
road."""

from datetime import datetime, timezone

from geoalchemy2.shape import from_shape
from shapely.geometry import LineString
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.corridor_loader import _post_with_retry
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.hydrology_features import RiverFeature
from app.db.session import get_sessionmaker

# Margin around the corridor's own bbox so rivers running just outside the
# segment polygons (but still relevant for "distance to river") aren't missed.
BBOX_MARGIN_DEG = 0.1


async def _corridor_bbox(db: AsyncSession, corridor: Corridor) -> tuple[float, float, float, float]:
    segments = (
        await db.execute(select(CorridorSegment).where(CorridorSegment.corridor_id == corridor.id))
    ).scalars().all()
    if not segments:
        raise ValueError(f"corridor '{corridor.code}' has no segments -- run /admin/corridors/reload first")

    from geoalchemy2.shape import to_shape

    lines = [to_shape(s.centerline) for s in segments]
    min_lon = min(line.bounds[0] for line in lines) - BBOX_MARGIN_DEG
    min_lat = min(line.bounds[1] for line in lines) - BBOX_MARGIN_DEG
    max_lon = max(line.bounds[2] for line in lines) + BBOX_MARGIN_DEG
    max_lat = max(line.bounds[3] for line in lines) + BBOX_MARGIN_DEG
    return (min_lon, min_lat, max_lon, max_lat)


async def _fetch_waterways(bbox: tuple[float, float, float, float]) -> list[dict]:
    min_lon, min_lat, max_lon, max_lat = bbox
    query = f"""
[out:json][timeout:120];
way["waterway"~"^(river|stream)$"]({min_lat},{min_lon},{max_lat},{max_lon});
out geom;
""".strip()
    settings = get_settings()
    resp = await _post_with_retry(settings.overpass_api_url, {"data": query})
    body = resp.json()
    if body.get("remark"):
        raise ValueError(f"Overpass returned a partial/incomplete result: {body['remark']}")
    return [el for el in body.get("elements", []) if el["type"] == "way" and el.get("geometry")]


async def fetch_rivers_for_corridor(db: AsyncSession, corridor: Corridor) -> dict:
    bbox = await _corridor_bbox(db, corridor)
    ways = await _fetch_waterways(bbox)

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
            await db.execute(select(RiverFeature).where(RiverFeature.osm_way_id == way["id"]))
        ).scalar_one_or_none()

        if existing is None:
            db.add(
                RiverFeature(
                    corridor_id=corridor.id,
                    osm_way_id=way["id"],
                    waterway_type=tags.get("waterway", "stream"),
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
    return {"new_river_features": new_count, "updated_river_features": updated_count, "total_ways_found": len(ways)}


async def fetch_rivers_for_corridor_code(code: str) -> dict:
    """Entry point for the admin trigger -- looks up the already-loaded
    Corridor row by code (run /admin/corridors/reload first)."""
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == code))).scalar_one_or_none()
        if corridor is None:
            raise ValueError(f"corridor '{code}' not found -- run /admin/corridors/reload first")
        return await fetch_rivers_for_corridor(db, corridor)
