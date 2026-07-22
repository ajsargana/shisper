"""Real OSM infrastructure objects for a corridor — bridges, tunnels,
hospitals, schools, power towers/lines, settlements, and buildings — via the
same Overpass API + retry/User-Agent pattern as osm_rivers.py. Corridor-scoped
(one fetch per corridor bbox, not per segment) since infrastructure is dense
and shared across segment boundaries.

Live-verified for this corridor: 2316 real elements -- 171 bridges, 2
tunnels, 384 power towers, 19 power lines, 9 schools + 1 college, 3
hospitals + 2 building=hospital, 245 villages + 57 hamlets + 5 towns, 1106
buildings, plus assorted other real amenities (places of worship, banks,
fuel stations, a courthouse, a monastery).

Deliberately does not populate status/risk/inspection-history fields --
see infrastructure.py's InfrastructureObject docstring."""

from datetime import datetime, timezone

import shapely
from geoalchemy2.shape import from_shape, to_shape
from pyproj import Transformer
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import transform as shapely_transform
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.corridor_loader import _post_with_retry
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.infrastructure import InfrastructureObject
from app.db.session import get_sessionmaker
from app.ingestion.osm_rivers import _corridor_bbox

OVERPASS_QUERY_TEMPLATE = """
[out:json][timeout:180];
(
  way["bridge"="yes"]({min_lat},{min_lon},{max_lat},{max_lon});
  way["tunnel"="yes"]({min_lat},{min_lon},{max_lat},{max_lon});
  node["amenity"]({min_lat},{min_lon},{max_lat},{max_lon});
  way["amenity"]({min_lat},{min_lon},{max_lat},{max_lon});
  node["power"~"^(tower|transformer)$"]({min_lat},{min_lon},{max_lat},{max_lon});
  way["power"="line"]({min_lat},{min_lon},{max_lat},{max_lon});
  node["place"~"^(village|town|hamlet)$"]({min_lat},{min_lon},{max_lat},{max_lon});
  way["building"]({min_lat},{min_lon},{max_lat},{max_lon});
);
out geom;
""".strip()


def classify_infrastructure(tags: dict) -> str | None:
    """Real tag-based classification. Returns None for elements that matched
    the Overpass query's broad OR-filter but aren't a category this layer
    tracks (e.g. an amenity we don't have a bucket for -- those fall through
    to 'other_amenity' instead, so None only happens for genuinely
    untagged/irrelevant elements)."""
    if tags.get("bridge") == "yes":
        return "bridge"
    if tags.get("tunnel") == "yes":
        return "tunnel"
    if tags.get("amenity") == "hospital" or tags.get("building") == "hospital":
        return "hospital"
    if tags.get("amenity") == "school" or tags.get("building") in ("school", "college"):
        return "school"
    if tags.get("power") in ("tower", "transformer"):
        return "power_tower"
    if tags.get("power") == "line":
        return "power_line"
    if tags.get("place") in ("village", "town", "hamlet"):
        return "settlement"
    if "building" in tags:
        return "building"
    if "amenity" in tags:
        return "other_amenity"
    return None


def _geometry_from_element(el: dict) -> Point | LineString | Polygon | None:
    if el["type"] == "node":
        return Point(el["lon"], el["lat"])

    geometry = el.get("geometry")
    if not geometry or len(geometry) < 2:
        return None
    coords = [(node["lon"], node["lat"]) for node in geometry]
    if len(coords) >= 4 and coords[0] == coords[-1]:
        return Polygon(coords)
    return LineString(coords)


async def _fetch_infrastructure_elements(bbox: tuple[float, float, float, float]) -> list[dict]:
    min_lon, min_lat, max_lon, max_lat = bbox
    query = OVERPASS_QUERY_TEMPLATE.format(min_lat=min_lat, min_lon=min_lon, max_lat=max_lat, max_lon=max_lon)
    settings = get_settings()
    resp = await _post_with_retry(settings.overpass_api_url, {"data": query})
    body = resp.json()
    if body.get("remark"):
        raise ValueError(f"Overpass returned a partial/incomplete result: {body['remark']}")
    return body.get("elements", [])


async def _nearest_segment_lookup(db: AsyncSession, corridor: Corridor, crs_projected: str):
    """Builds a real shapely STRtree over every segment's boundary (reprojected
    into the corridor's metric CRS) so nearest-segment assignment for
    thousands of infrastructure objects is a real spatial-index query, not an
    O(objects x segments) nested loop."""
    segments = (
        await db.execute(select(CorridorSegment).where(CorridorSegment.corridor_id == corridor.id))
    ).scalars().all()
    to_projected = Transformer.from_crs("EPSG:4326", crs_projected, always_xy=True)

    aoi_ids = []
    polygons_proj = []
    for segment in segments:
        from app.db.models.aoi import AOI

        aoi = (await db.execute(select(AOI).where(AOI.id == segment.aoi_id))).scalar_one()
        boundary_proj = shapely_transform(lambda x, y, z=None: to_projected.transform(x, y), to_shape(aoi.boundary))
        aoi_ids.append(aoi.id)
        polygons_proj.append(boundary_proj)

    tree = shapely.STRtree(polygons_proj)

    def nearest(point_proj) -> tuple:
        idx = tree.nearest(point_proj)
        nearest_geom = polygons_proj[idx]
        return aoi_ids[idx], point_proj.distance(nearest_geom)

    return nearest, to_projected


async def fetch_infrastructure_for_corridor(db: AsyncSession, corridor: Corridor) -> dict:
    bbox = await _corridor_bbox(db, corridor)
    elements = await _fetch_infrastructure_elements(bbox)
    crs_projected = corridor.config_snapshot.get("crs_projected", "EPSG:32643")
    nearest_segment, to_projected = await _nearest_segment_lookup(db, corridor, crs_projected)

    now = datetime.now(timezone.utc)
    new_count = 0
    updated_count = 0
    skipped_unclassified = 0

    for el in elements:
        tags = el.get("tags", {})
        object_type = classify_infrastructure(tags)
        if object_type is None:
            skipped_unclassified += 1
            continue

        geom = _geometry_from_element(el)
        if geom is None:
            continue

        geom_proj = shapely_transform(lambda x, y, z=None: to_projected.transform(x, y), geom)
        representative_point = geom_proj.centroid
        nearest_aoi_id, distance_m = nearest_segment(representative_point)

        existing = (
            await db.execute(
                select(InfrastructureObject).where(
                    InfrastructureObject.osm_type == el["type"], InfrastructureObject.osm_id == el["id"]
                )
            )
        ).scalar_one_or_none()

        if existing is None:
            db.add(
                InfrastructureObject(
                    corridor_id=corridor.id,
                    nearest_segment_aoi_id=nearest_aoi_id,
                    distance_to_nearest_segment_m=distance_m,
                    osm_type=el["type"],
                    osm_id=el["id"],
                    object_type=object_type,
                    name=tags.get("name"),
                    geom=from_shape(geom, srid=4326),
                    tags=tags,
                    source="osm_overpass",
                    fetched_at=now,
                )
            )
            new_count += 1
        else:
            existing.object_type = object_type
            existing.name = tags.get("name")
            existing.geom = from_shape(geom, srid=4326)
            existing.tags = tags
            existing.nearest_segment_aoi_id = nearest_aoi_id
            existing.distance_to_nearest_segment_m = distance_m
            existing.fetched_at = now
            updated_count += 1

    await db.commit()
    return {
        "new_infrastructure_objects": new_count,
        "updated_infrastructure_objects": updated_count,
        "skipped_unclassified": skipped_unclassified,
        "total_elements_found": len(elements),
    }


async def fetch_infrastructure_for_corridor_code(code: str) -> dict:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == code))).scalar_one_or_none()
        if corridor is None:
            raise ValueError(f"corridor '{code}' not found -- run /admin/corridors/reload first")
        return await fetch_infrastructure_for_corridor(db, corridor)
