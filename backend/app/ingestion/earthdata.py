"""NASA Earthdata adapter (Landsat via HLS, MODIS snow cover) — secondary/
future source, coded against the real public CMR (Common Metadata Repository)
granule search API. Granule *search* works without credentials (confirmed
live against real HLS Landsat and MOD10A1 granules over Shisper Lake, the
platform's original AOI — not yet re-verified over Badsawat Lake);
downloading the actual .tif/.hdf assets from LP DAAC requires an Earthdata
Login (EARTHDATA_USERNAME/PASSWORD) via `earthaccess`.

Same degraded pattern as cdse_sentinel.py: without credentials, discovered
granules are registered as status='pending_credentials' and left there —
no scene.sentinel2.ingested-equivalent event is published since there's no
analysis plugin wired to Landsat/MODIS bands in v1."""

from datetime import datetime, timedelta, timezone

import httpx
from geoalchemy2.shape import from_shape, to_shape
from shapely.geometry import Polygon
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.scenes import SatelliteScene
from app.db.session import get_sessionmaker
from app.ingestion.common import run_for_active_aois

CMR_GRANULES_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"


def _has_credentials() -> bool:
    settings = get_settings()
    return bool(settings.earthdata_username and settings.earthdata_password)


async def search_granules(
    bbox: tuple[float, float, float, float], short_name: str, since: datetime, page_size: int = 10
) -> list[dict]:
    params = {
        "short_name": short_name,
        "bounding_box": ",".join(str(v) for v in bbox),
        "temporal": f"{since.strftime('%Y-%m-%dT%H:%M:%SZ')},{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}",
        "page_size": page_size,
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(CMR_GRANULES_URL, params=params)
        resp.raise_for_status()
        return resp.json()["feed"].get("entry", [])


def _footprint_from_polygons(entry: dict):
    polygons = entry.get("polygons")
    if not polygons:
        return None
    # CMR encodes each ring as a flat "lat lon lat lon ..." string.
    coords = [float(v) for v in polygons[0][0].split()]
    points = [(coords[i + 1], coords[i]) for i in range(0, len(coords), 2)]
    return Polygon(points)


async def ingest_earthdata_for_aoi(db: AsyncSession, aoi: AOI, since: datetime) -> dict:
    cfg = aoi.config_snapshot["data_sources"]["earthdata"]
    bbox = _aoi_bbox(aoi)
    has_creds = _has_credentials()
    status = "discovered" if has_creds else "pending_credentials"

    new_scenes = 0
    for short_name in cfg["collections"]:
        granules = await search_granules(bbox, short_name, since)
        for entry in granules:
            scene_id = f"earthdata:{entry['id']}"
            existing = await db.execute(
                select(SatelliteScene).where(SatelliteScene.scene_id == scene_id, SatelliteScene.aoi_id == aoi.id)
            )
            if existing.scalar_one_or_none() is not None:
                continue

            geom = _footprint_from_polygons(entry)
            if geom is None:
                continue

            scene = SatelliteScene(
                aoi_id=aoi.id,
                source="earthdata",
                scene_id=scene_id,
                acquired_at=datetime.fromisoformat(entry["time_start"].replace("Z", "+00:00")),
                ingested_at=datetime.now(timezone.utc),
                cloud_cover=float(entry["cloud_cover"]) if "cloud_cover" in entry else None,
                footprint=from_shape(geom, srid=4326),
                status=status,
                storage_path=None,
                metadata_={"collection": short_name, "cmr_id": entry["id"], "title": entry.get("title")},
            )
            db.add(scene)
            new_scenes += 1

    await db.commit()
    return {
        "new_scenes": new_scenes,
        "credentials_configured": has_creds,
        "note": "granules registered as 'pending_credentials' until EARTHDATA_USERNAME/PASSWORD are set"
        if not has_creds else "credentials present, but authenticated download is not yet implemented",
    }


def _aoi_bbox(aoi: AOI) -> tuple[float, float, float, float]:
    return to_shape(aoi.boundary).bounds


async def ingest_earthdata_for_all_active_aois() -> dict[str, dict]:
    sessionmaker = get_sessionmaker()
    since = datetime.now(timezone.utc) - timedelta(days=30)
    async with sessionmaker() as db:
        return await run_for_active_aois(db, "earthdata", lambda db, aoi: ingest_earthdata_for_aoi(db, aoi, since))


async def poll_earthdata(ctx) -> dict[str, dict]:
    return await ingest_earthdata_for_all_active_aois()
