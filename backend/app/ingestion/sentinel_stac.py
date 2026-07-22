"""Sentinel-1/2 adapter — Element84's `earth-search` public STAC API over the
AWS Open Data Sentinel COG buckets. No credentials required, unlike Copernicus
Data Space Ecosystem (cdse_sentinel.py, milestone M11) — this is what proves
the full ingestion -> segmentation -> metrics chain on real, live imagery
without waiting on user-supplied credentials.

v1 only chains Sentinel-2 scenes through cloud_mask/water_segmentation (NDWI
needs optical bands). Sentinel-1 SAR scenes are discovered and recorded for
future SAR-based analysis but not yet processed further."""

from datetime import datetime, timezone

from geoalchemy2.shape import from_shape, to_shape
from pystac_client import Client
from shapely.geometry import shape as shapely_shape
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.scenes import SatelliteScene
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.types import EventPayload, EventType
from app.ingestion.common import run_for_active_aois

# Assets needed downstream by cloud_mask/water_segmentation — keeping only
# these (rather than all ~30 asset hrefs) keeps the stored scene metadata small.
S2_ASSETS_OF_INTEREST = ("green", "nir", "scl", "blue", "red", "swir16")

COLLECTION_EVENT_TYPES = {
    "sentinel-2-l2a": EventType.SCENE_SENTINEL2_INGESTED,
    "sentinel-1-grd": EventType.SCENE_SENTINEL1_INGESTED,
}


def search_scenes(stac_url: str, bbox: tuple[float, float, float, float], collections: list[str],
                   max_cloud_cover: float, max_items_per_collection: int = 3,
                   datetime_range: str | None = None) -> list:
    """Queries each real collection separately with its own `max_items`
    cap, rather than one combined search across collections. A combined
    search sorted by datetime -- the original approach -- let whichever
    collection revisits more often (Sentinel-1, two satellites on a
    6-12 day repeat) crowd out the other, so a segment could easily get 5
    real Sentinel-1 items and only 1 real Sentinel-2 item -- not enough for
    vegetation_change_detection to have a second real NDVI observation to
    diff against on the very first ingestion run.

    `datetime_range` (native `pystac_client` "start/end" ISO string) is
    optional and additive -- omitting it preserves the live path's existing
    "most recent" behavior unchanged. Passing it is what lets
    `landslide_hazard_engine/backtest.py` query real historical scenes around
    an arbitrary past date instead of "now"."""
    client = Client.open(stac_url)
    items = []
    for collection in collections:
        query = {"eo:cloud_cover": {"lt": max_cloud_cover}} if collection == "sentinel-2-l2a" else None
        search = client.search(
            collections=[collection],
            bbox=bbox,
            query=query,
            datetime=datetime_range,
            sortby=[{"field": "properties.datetime", "direction": "desc"}],
            max_items=max_items_per_collection,
        )
        items.extend(search.items())
    return items


async def ingest_sentinel_stac_for_aoi(db: AsyncSession, aoi: AOI) -> dict:
    settings = get_settings()
    cfg = aoi.config_snapshot["data_sources"]["sentinel_stac"]
    boundary = to_shape(aoi.boundary)
    bbox = boundary.bounds

    items = search_scenes(
        settings.sentinel_stac_url, bbox, cfg["collections"], cfg["max_cloud_cover_pct"],
        max_items_per_collection=3,
    )

    new_scenes = 0
    for item in items:
        existing = await db.execute(
            select(SatelliteScene).where(SatelliteScene.scene_id == item.id, SatelliteScene.aoi_id == aoi.id)
        )
        if existing.scalar_one_or_none() is not None:
            continue

        collection = item.collection_id
        event_type = COLLECTION_EVENT_TYPES.get(collection)
        assets = {
            key: item.assets[key].href
            for key in S2_ASSETS_OF_INTEREST
            if key in item.assets
        }
        scene = SatelliteScene(
            aoi_id=aoi.id,
            source="sentinel_stac",
            scene_id=item.id,
            acquired_at=item.datetime,
            ingested_at=datetime.now(timezone.utc),
            cloud_cover=item.properties.get("eo:cloud_cover"),
            footprint=from_shape(shapely_shape(item.geometry), srid=4326),
            status="downloaded",  # COG assets are remotely readable, no local download step
            storage_path=None,
            metadata_={"collection": collection, "assets": assets, **item.properties},
        )
        db.add(scene)
        await db.commit()
        await db.refresh(scene)
        new_scenes += 1

        if event_type is not None:
            await publish_event(
                db, event_type,
                EventPayload(
                    aoi_id=aoi.id,
                    occurred_at=scene.acquired_at,
                    data={"scene_id": scene.scene_id},
                ),
            )

    return {"new_scenes": new_scenes, "items_seen": len(items)}


async def ingest_sentinel_stac_for_all_active_aois() -> dict[str, dict]:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        return await run_for_active_aois(db, "sentinel_stac", ingest_sentinel_stac_for_aoi)


async def poll_sentinel_stac(ctx) -> dict[str, dict]:
    return await ingest_sentinel_stac_for_all_active_aois()
