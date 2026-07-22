"""Copernicus DEM GLO-30 adapter — public AWS Open Data bucket, no credentials
required. Downloads the 1-degree tile(s) covering an AOI's buffered bounding
box, mosaics if more than one tile is needed, clips to the buffer, and stores
the result as a DEMTile row. Runs once at AOI onboarding (or on admin demand),
not on a recurring cron — DEM data for a fixed AOI boundary doesn't change."""

import math
from datetime import datetime, timezone
from pathlib import Path

import httpx
import rasterio
from geoalchemy2.shape import from_shape, to_shape
from rasterio.mask import mask as rasterio_mask
from rasterio.merge import merge as rasterio_merge
from shapely.geometry import box, mapping
from sqlalchemy.ext.asyncio import AsyncSession

from sqlalchemy import select

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.dem import DEMTile
from app.db.session import get_sessionmaker
from app.ingestion.common import run_for_active_aois

TILE_URL_TEMPLATE = (
    "https://copernicus-dem-30m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_10_{lat_label}_00_{lon_label}_00_DEM/"
    "Copernicus_DSM_COG_10_{lat_label}_00_{lon_label}_00_DEM.tif"
)


def _tile_label(lat_deg: int, lon_deg: int) -> tuple[str, str]:
    lat_label = f"N{lat_deg:02d}" if lat_deg >= 0 else f"S{-lat_deg:02d}"
    lon_label = f"E{lon_deg:03d}" if lon_deg >= 0 else f"W{-lon_deg:03d}"
    return lat_label, lon_label


def tiles_covering_bbox(min_lon: float, min_lat: float, max_lon: float, max_lat: float) -> list[str]:
    """Copernicus DEM GLO-30 is tiled on 1-degree cells named by their
    south-west corner, e.g. tile N36_00_E074_00 covers [74,75) x [36,37)."""
    lat0, lat1 = math.floor(min_lat), math.floor(max_lat)
    lon0, lon1 = math.floor(min_lon), math.floor(max_lon)
    urls = []
    for lat_deg in range(lat0, lat1 + 1):
        for lon_deg in range(lon0, lon1 + 1):
            lat_label, lon_label = _tile_label(lat_deg, lon_deg)
            urls.append(TILE_URL_TEMPLATE.format(lat_label=lat_label, lon_label=lon_label))
    return urls


async def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(timeout=120) as client:
        async with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as f:
                async for chunk in resp.aiter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)


def _buffered_bbox(aoi: AOI, buffer_km: float) -> tuple[float, float, float, float]:
    boundary = to_shape(aoi.boundary)
    min_lon, min_lat, max_lon, max_lat = boundary.bounds
    # Rough degrees-per-km at this latitude; fine for a buffer margin, not for area math.
    lat_buffer_deg = buffer_km / 111.0
    lon_buffer_deg = buffer_km / (111.0 * math.cos(math.radians((min_lat + max_lat) / 2)))
    return (
        min_lon - lon_buffer_deg,
        min_lat - lat_buffer_deg,
        max_lon + lon_buffer_deg,
        max_lat + lat_buffer_deg,
    )


async def fetch_dem_for_aoi(db: AsyncSession, aoi: AOI) -> DEMTile:
    settings = get_settings()
    dem_cfg = aoi.config_snapshot["data_sources"]["copernicus_dem"]
    bbox = _buffered_bbox(aoi, dem_cfg["buffer_km"])

    tile_urls = tiles_covering_bbox(*bbox)
    # Shared across every AOI, not per-AOI: many AOIs (e.g. 100+ corridor
    # segments) commonly fall in the same real 1-degree tile, and each tile
    # is tens of MB -- downloading it once and reusing it avoids redundant
    # real downloads (verified live: without this, 102 segments each pulled
    # their own 41MB copy of the identical tile).
    raw_dir = Path(settings.data_dir) / "_dem_tile_cache" / "raw"
    downloaded_paths = []
    for url in tile_urls:
        dest = raw_dir / Path(url).name
        if not dest.exists():
            await _download(url, dest)
        downloaded_paths.append(dest)

    srcs = [rasterio.open(p) for p in downloaded_paths]
    try:
        if len(srcs) > 1:
            mosaic, mosaic_transform = rasterio_merge(srcs)
            mosaic_meta = srcs[0].meta.copy()
            mosaic_meta.update(
                height=mosaic.shape[1], width=mosaic.shape[2], transform=mosaic_transform
            )
        else:
            mosaic = srcs[0].read()
            mosaic_transform = srcs[0].transform
            mosaic_meta = srcs[0].meta.copy()

        clip_geom = [mapping(box(*bbox))]
        processed_dir = Path(settings.data_dir) / aoi.code / "dem"
        processed_dir.mkdir(parents=True, exist_ok=True)
        out_path = processed_dir / f"{dem_cfg['product']}.tif"

        mosaic_meta.update(driver="GTiff", height=mosaic.shape[1], width=mosaic.shape[2], transform=mosaic_transform)
        with rasterio.io.MemoryFile() as memfile:
            with memfile.open(**mosaic_meta) as tmp_ds:
                tmp_ds.write(mosaic)
                clipped, clipped_transform = rasterio_mask(tmp_ds, clip_geom, crop=True)
            clipped_meta = mosaic_meta.copy()
            clipped_meta.update(
                height=clipped.shape[1], width=clipped.shape[2], transform=clipped_transform
            )
            with rasterio.open(out_path, "w", **clipped_meta) as dst:
                dst.write(clipped)
                resolution_m = abs(clipped_transform.a) * 111_000  # ~metres/degree at the equator
    finally:
        for s in srcs:
            s.close()

    dem_tile = DEMTile(
        aoi_id=aoi.id,
        source=f"copernicus_{dem_cfg['product']}",
        file_path=str(out_path),
        resolution_m=resolution_m,
        bbox=from_shape(box(*bbox), srid=4326),
        downloaded_at=datetime.now(timezone.utc),
    )
    db.add(dem_tile)
    await db.commit()
    await db.refresh(dem_tile)
    return dem_tile


async def fetch_dem_for_all_active_aois() -> dict[str, str]:
    """Entry point shared by the admin run-now endpoint and AOI onboarding.
    DEM tiles don't change for a fixed AOI boundary, so this isn't cron-polled —
    re-run manually if the AOI boundary or DEM source config changes. Skips
    any AOI that already has a DEMTile row, so a retried batch run (e.g.
    after a transient network failure partway through 100+ AOIs) resumes
    instead of re-processing everything from the start."""
    async def _one(db, aoi):
        existing = (
            await db.execute(select(DEMTile).where(DEMTile.aoi_id == aoi.id).order_by(DEMTile.downloaded_at.desc()).limit(1))
        ).scalar_one_or_none()
        if existing is not None:
            return existing.file_path
        dem_tile = await fetch_dem_for_aoi(db, aoi)
        return dem_tile.file_path

    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        return await run_for_active_aois(db, "copernicus_dem", _one)
