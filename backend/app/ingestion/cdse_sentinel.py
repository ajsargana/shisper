"""Copernicus Data Space Ecosystem adapter — secondary/future Sentinel-1/2
source, coded against the real CDSE OData catalog + OAuth2 token APIs.
Catalog search works without credentials (confirmed live against real
Shisper Lake products); actual band access requires an authenticated
download of the full .SAFE product, which needs CDSE_CLIENT_ID/SECRET.

Without credentials, discovered scenes are registered with
status='pending_credentials' and left there — this adapter does NOT publish
scene.sentinel2.ingested, since that would trigger cloud_mask/water_segmentation
expecting COG asset hrefs this source doesn't provide without auth. Once the
user supplies CDSE_CLIENT_ID/CDSE_CLIENT_SECRET, wiring up the actual
authenticated download + band extraction is future work (see plan M11)."""

from datetime import datetime, timedelta, timezone

import httpx
from geoalchemy2.shape import from_shape, to_shape
from shapely.geometry import shape as shapely_shape
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.scenes import SatelliteScene
from app.db.session import get_sessionmaker
from app.ingestion.common import active_aois_for_source

CATALOG_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
TOKEN_URL = "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"


async def get_access_token() -> str | None:
    settings = get_settings()
    if not settings.cdse_client_id or not settings.cdse_client_secret:
        return None
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            TOKEN_URL,
            data={
                "grant_type": "client_credentials",
                "client_id": settings.cdse_client_id,
                "client_secret": settings.cdse_client_secret,
            },
        )
        resp.raise_for_status()
        return resp.json()["access_token"]


async def search_products(
    bbox: tuple[float, float, float, float], collection: str, since: datetime, top: int = 10
) -> list[dict]:
    min_lon, min_lat, max_lon, max_lat = bbox
    wkt = (
        f"POLYGON(({min_lon} {min_lat}, {max_lon} {min_lat}, "
        f"{max_lon} {max_lat}, {min_lon} {max_lat}, {min_lon} {min_lat}))"
    )
    filter_str = (
        f"Collection/Name eq '{collection}' and "
        f"OData.CSC.Intersects(area=geography'SRID=4326;{wkt}') and "
        f"ContentDate/Start gt {since.strftime('%Y-%m-%dT%H:%M:%S.000Z')}"
    )
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(CATALOG_URL, params={"$filter": filter_str, "$top": top, "$orderby": "ContentDate/Start desc"})
        resp.raise_for_status()
        return resp.json().get("value", [])


def _footprint_geom(product: dict):
    geo = product.get("GeoFootprint")
    if geo is None:
        return None
    return shapely_shape(geo)


async def ingest_cdse_for_aoi(db: AsyncSession, aoi: AOI, since: datetime) -> dict:
    cfg = aoi.config_snapshot["data_sources"]["cdse_sentinel"]
    bbox = to_shape(aoi.boundary).bounds
    token = await get_access_token()
    status = "discovered" if token else "pending_credentials"

    new_scenes = 0
    for collection in cfg["collections"]:
        products = await search_products(bbox, collection, since)
        for product in products:
            scene_id = f"cdse:{product['Id']}"
            existing = await db.execute(select(SatelliteScene).where(SatelliteScene.scene_id == scene_id))
            if existing.scalar_one_or_none() is not None:
                continue

            geom = _footprint_geom(product)
            if geom is None:
                continue

            scene = SatelliteScene(
                aoi_id=aoi.id,
                source="cdse",
                scene_id=scene_id,
                acquired_at=datetime.fromisoformat(product["ContentDate"]["Start"].replace("Z", "+00:00")),
                ingested_at=datetime.now(timezone.utc),
                cloud_cover=None,
                footprint=from_shape(geom, srid=4326),
                status=status,
                storage_path=None,
                metadata_={"collection": collection, "cdse_product_id": product["Id"], "name": product["Name"]},
            )
            db.add(scene)
            new_scenes += 1

    await db.commit()
    return {
        "new_scenes": new_scenes,
        "credentials_configured": token is not None,
        "note": "scenes registered as 'pending_credentials' until CDSE_CLIENT_ID/SECRET are set"
        if token is None else "credentials present, but authenticated download is not yet implemented",
    }


async def ingest_cdse_for_all_active_aois() -> dict[str, dict]:
    sessionmaker = get_sessionmaker()
    since = datetime.now(timezone.utc) - timedelta(days=30)
    results: dict[str, dict] = {}
    async with sessionmaker() as db:
        for aoi in await active_aois_for_source(db, "cdse_sentinel"):
            results[aoi.code] = await ingest_cdse_for_aoi(db, aoi, since)
    return results


async def poll_cdse(ctx) -> dict[str, dict]:
    return await ingest_cdse_for_all_active_aois()
