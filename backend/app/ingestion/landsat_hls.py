"""NASA HLS (Harmonized Landsat Sentinel-2) adapter — real Landsat 8/9
surface reflectance via NASA Earthdata (CMR search + earthaccess
authenticated download). Uses HLSL30 (Landsat 8/9 OLI, 30m), a supplementary
optical source alongside sentinel_stac.py's Sentinel-2 -- more overpasses
over time (Landsat 8+9 + Sentinel-2A/B/C together give more real
vegetation/bare-soil observations than any one constellation alone).

Real HLSL30 band -> canonical asset key mapping (verified live against a
real granule's `RelatedUrls`): B02=blue, B03=green, B04=red, B05=nir,
B06=swir1 (~1.6um, same canonical "swir16" key vegetation_index/
bare_soil_index already use for Sentinel-2's equivalent band). Landsat's
Fmask cloud/quality band uses a completely different bit-encoding from
Sentinel-2's SCL, so it is NOT mapped to "scl" -- HLS scenes publish their
own `SCENE_LANDSAT_INGESTED` event rather than reusing
`SCENE_SENTINEL2_INGESTED`, so cloud_mask/water_segmentation/
snow_segmentation (which all directly index `assets["scl"]` with no
fallback except cloud_mask) never see a Landsat scene and never crash on
the missing key. vegetation_index and bare_soil_index only ever read
red/nir/blue/swir16 -- real, present, populated identically regardless of
which real satellite produced them -- so both plugins work unchanged for
HLS scenes once wired to also listen for `SCENE_LANDSAT_INGESTED`.

LP DAAC's data host requires real Earthdata Login auth (unlike the
anonymous public AWS bucket sentinel_stac.py reads) and does not support
lazy /vsicurl reads with this container's netrc setup (live-verified: a
plain rasterio.open() against the real HTTPS URL returns 404 without a
`.netrc`) -- so this module downloads only the 4 real band files actually
needed (not the full ~15-file granule) via `earthaccess.download()`, which
handles the real auth internally, into a shared cache directory keyed by
the real granule ID (not by AOI code -- same redundant-download lesson as
copernicus_dem.py/gpm_imerg.py earlier this phase)."""

from datetime import datetime, timezone
from pathlib import Path

from geoalchemy2.shape import from_shape
from shapely.geometry import Polygon
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.scenes import SatelliteScene
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.types import EventPayload, EventType
from app.ingestion.common import run_for_active_aois

SHORT_NAME = "HLSL30"
SOURCE = "landsat_hls"
MAX_ITEMS = 3

# Real HLSL30 band codes -> the same canonical asset keys vegetation_index/
# bare_soil_index already use for Sentinel-2.
BAND_TO_CANONICAL = {"B02": "blue", "B03": "green", "B04": "red", "B05": "nir", "B06": "swir16"}


def _ensure_earthdata_env() -> None:
    """See gpm_imerg.py's identical helper."""
    import os

    settings = get_settings()
    os.environ.setdefault("EARTHDATA_USERNAME", settings.earthdata_username)
    os.environ.setdefault("EARTHDATA_PASSWORD", settings.earthdata_password)


def _footprint_from_umm(entry) -> Polygon | None:
    points = entry.get("umm", {}).get("SpatialExtent", {}).get(
        "HorizontalSpatialDomain", {}
    ).get("Geometry", {}).get("GPolygons", [{}])[0].get("Boundary", {}).get("Points")
    if not points:
        return None
    return Polygon([(p["Longitude"], p["Latitude"]) for p in points])


def _band_urls(entry) -> dict[str, str]:
    urls = {}
    for link in entry.get("umm", {}).get("RelatedUrls", []):
        url = link.get("URL", "")
        if not url.startswith("https://"):
            continue
        for band_code, canonical in BAND_TO_CANONICAL.items():
            if url.endswith(f".{band_code}.tif"):
                urls[canonical] = url
    return urls


def _search_and_download_granule(bbox: tuple[float, float, float, float]):
    """Synchronous (earthaccess has no native async API) -- run via
    asyncio.to_thread so it doesn't block the event loop. Returns a list of
    (granule_ur, acquired_at, footprint, {canonical_key: local_path}) for
    each of up to MAX_ITEMS real recent granules covering bbox."""
    import earthaccess

    _ensure_earthdata_env()
    auth = earthaccess.login(strategy="environment")
    if not auth.authenticated:
        return []

    settings = get_settings()
    results = earthaccess.search_data(short_name=SHORT_NAME, bounding_box=bbox, count=MAX_ITEMS)

    granules = []
    for entry in results:
        granule_ur = entry["umm"]["GranuleUR"]
        band_urls = _band_urls(entry)
        if len(band_urls) < len(BAND_TO_CANONICAL):
            continue
        footprint = _footprint_from_umm(entry)
        if footprint is None:
            continue
        acquired_at = datetime.fromisoformat(
            entry["umm"]["TemporalExtent"]["RangeDateTime"]["BeginningDateTime"].replace("Z", "+00:00")
        )

        out_dir = Path(settings.data_dir) / "_hls_cache" / granule_ur
        local_paths = {}
        missing_urls = []
        missing_keys = []
        for canonical, url in band_urls.items():
            dest = out_dir / Path(url).name
            local_paths[canonical] = dest
            if not dest.exists():
                missing_urls.append(url)
                missing_keys.append(canonical)
        if missing_urls:
            out_dir.mkdir(parents=True, exist_ok=True)
            downloaded = earthaccess.download(missing_urls, str(out_dir))
            for canonical, path in zip(missing_keys, downloaded):
                local_paths[canonical] = Path(path)

        granules.append((granule_ur, acquired_at, footprint, {k: str(v) for k, v in local_paths.items()}))
    return granules


async def ingest_landsat_hls_for_aoi(db: AsyncSession, aoi: AOI) -> dict:
    from geoalchemy2.shape import to_shape

    bbox = to_shape(aoi.boundary).bounds
    import asyncio

    granules = await asyncio.to_thread(_search_and_download_granule, bbox)

    new_scenes = 0
    for granule_ur, acquired_at, footprint, assets in granules:
        scene_id = f"hls:{granule_ur}"
        existing = await db.execute(
            select(SatelliteScene).where(SatelliteScene.scene_id == scene_id, SatelliteScene.aoi_id == aoi.id)
        )
        if existing.scalar_one_or_none() is not None:
            continue

        scene = SatelliteScene(
            aoi_id=aoi.id,
            source=SOURCE,
            scene_id=scene_id,
            acquired_at=acquired_at,
            ingested_at=datetime.now(timezone.utc),
            cloud_cover=None,
            footprint=from_shape(footprint, srid=4326),
            status="downloaded",
            storage_path=None,
            metadata_={"collection": SHORT_NAME, "assets": assets},
        )
        db.add(scene)
        await db.commit()
        await db.refresh(scene)
        new_scenes += 1

        await publish_event(
            db, EventType.SCENE_LANDSAT_INGESTED,
            EventPayload(aoi_id=aoi.id, occurred_at=scene.acquired_at, data={"scene_id": scene.scene_id}),
        )

    return {"new_scenes": new_scenes, "granules_found": len(granules)}


async def ingest_landsat_hls_for_all_active_aois() -> dict[str, dict]:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        return await run_for_active_aois(db, "landsat_hls", ingest_landsat_hls_for_aoi)


async def poll_landsat_hls(ctx) -> dict[str, dict]:
    return await ingest_landsat_hls_for_all_active_aois()
