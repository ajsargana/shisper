"""Real active fault traces from the GEM Foundation's Global Active Faults
Database (github.com/GEMScienceTools/gem-global-active-faults, CC BY-SA 4.0)
-- a global, scientifically-curated dataset (EMME catalog for this region),
not a fabricated or hand-drawn fault line. Live-verified: 3 real fault
traces intersect this exact corridor's bbox, one (ME_PK21s1s1) essentially
on the corridor itself. Unblocks the hazard engine's `distance_to_fault_km`
factor for real -- lithology/engineering-geological-class remain
unimplemented (see geology.py's module docstring for why)."""

from datetime import datetime, timezone

import httpx
from geoalchemy2.shape import from_shape
from shapely.geometry import shape
from shapely.geometry.base import BaseGeometry
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.corridor import Corridor
from app.db.models.geology import FaultTrace
from app.db.session import get_sessionmaker
from app.ingestion.osm_rivers import _corridor_bbox

GEM_FAULTS_URL = (
    "https://raw.githubusercontent.com/GEMScienceTools/"
    "gem-global-active-faults/master/geojson/gem_active_faults_harmonized.geojson"
)
SOURCE = "gem_global_active_faults"


def _intersects_bbox(geom: BaseGeometry, bbox: tuple[float, float, float, float]) -> bool:
    min_lon, min_lat, max_lon, max_lat = bbox
    g_min_lon, g_min_lat, g_max_lon, g_max_lat = geom.bounds
    return not (g_max_lon < min_lon or g_min_lon > max_lon or g_max_lat < min_lat or g_min_lat > max_lat)


async def _fetch_gem_faults_geojson() -> list[dict]:
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.get(GEM_FAULTS_URL)
    resp.raise_for_status()
    return resp.json()["features"]


async def fetch_faults_for_corridor(db: AsyncSession, corridor: Corridor) -> dict:
    bbox = await _corridor_bbox(db, corridor)
    features = await _fetch_gem_faults_geojson()

    matched = []
    for feature in features:
        geom = shape(feature["geometry"])
        if _intersects_bbox(geom, bbox):
            matched.append((feature, geom))

    now = datetime.now(timezone.utc)
    await db.execute(delete(FaultTrace).where(FaultTrace.corridor_id == corridor.id))

    for feature, geom in matched:
        props = feature["properties"]
        db.add(
            FaultTrace(
                corridor_id=corridor.id,
                source=SOURCE,
                source_catalog_id=str(props.get("catalog_id")),
                slip_type=props.get("slip_type"),
                average_dip=props.get("average_dip"),
                average_rake=props.get("average_rake"),
                net_slip_rate=props.get("net_slip_rate"),
                epistemic_quality=props.get("epistemic_quality"),
                properties=props,
                geom=from_shape(geom, srid=4326),
                fetched_at=now,
            )
        )

    await db.commit()
    return {"fault_traces_stored": len(matched), "total_global_features_checked": len(features)}


async def fetch_faults_for_corridor_code(code: str) -> dict:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        corridor = (await db.execute(select(Corridor).where(Corridor.code == code))).scalar_one_or_none()
        if corridor is None:
            raise ValueError(f"corridor '{code}' not found -- run /admin/corridors/reload first")
        return await fetch_faults_for_corridor(db, corridor)
