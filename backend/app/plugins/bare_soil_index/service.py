"""Orchestrates the bare_soil_index plugin: reads red/nir/blue (native 10m)
and swir16 (native 20m) from the same Sentinel-2 scene already fetched by
sentinel_stac.py, resamples swir16 onto the 10m grid (bilinear -- it's a
continuous reflectance value, not a categorical mask), computes BSI, and
writes a bsi RasterProduct. Same parallel-branch pattern as vegetation_index
and snow_segmentation off scene.sentinel2.ingested."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import rasterio.transform
from geoalchemy2.shape import to_shape
from pyproj import Transformer
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.raster_io import read_window, resample_to_match
from app.db.models.aoi import AOI
from app.db.models.rasters import RasterProduct
from app.db.models.scenes import SatelliteScene
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.registry import on_event
from app.events.types import EventPayload, EventType
from app.plugins.bare_soil_index.core import compute_bsi

PLUGIN_NAME = "bare_soil_index"
PLUGIN_VERSION = "0.1.0"


def _aoi_bbox(aoi: AOI) -> tuple[float, float, float, float]:
    return to_shape(aoi.boundary).bounds


async def run_bare_soil_index(db: AsyncSession, aoi: AOI, scene: SatelliteScene) -> RasterProduct:
    assets = scene.metadata_["assets"]
    bbox = _aoi_bbox(aoi)

    red, transform, crs = read_window(assets["red"], bbox)
    nir, _, _ = read_window(assets["nir"], bbox)
    blue, _, _ = read_window(assets["blue"], bbox)
    n, m = min(red.shape[0], nir.shape[0], blue.shape[0]), min(red.shape[1], nir.shape[1], blue.shape[1])
    red, nir, blue = red[:n, :m], nir[:n, :m], blue[:n, :m]

    swir_native, swir_transform, swir_crs = read_window(assets["swir16"], bbox)
    swir = resample_to_match(
        swir_native.astype(np.float64), swir_transform, swir_crs,
        (n, m), transform, crs, categorical=False,
    )

    bsi = compute_bsi(swir, red, nir, blue)

    # Real location of the max_bsi pixel, not just its value -- display-only,
    # never fed into the hazard engine's weighted score (same pattern as
    # NDVI's min_ndvi_hotspot_lat/lon and InSAR's max_abs_los_hotspot_lat/lon).
    finite = np.isfinite(bsi)
    hotspot_lat = hotspot_lon = None
    if finite.any():
        masked_for_argmax = np.where(finite, bsi, -np.inf)
        hotspot_row, hotspot_col = np.unravel_index(np.argmax(masked_for_argmax), bsi.shape)
        hotspot_x, hotspot_y = rasterio.transform.xy(transform, hotspot_row, hotspot_col)
        to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        hotspot_lon, hotspot_lat = to_wgs84.transform(hotspot_x, hotspot_y)

    settings = get_settings()
    now = datetime.now(timezone.utc)
    out_dir = Path(settings.data_dir) / aoi.code / "sentinel2" / scene.scene_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "bsi.tif"
    with rasterio.open(
        out_path, "w", driver="GTiff", height=bsi.shape[0], width=bsi.shape[1],
        count=1, dtype="float64", crs=crs, transform=transform,
    ) as dst:
        dst.write(bsi, 1)

    raster = RasterProduct(
        aoi_id=aoi.id, scene_id=scene.id, product_type="bsi",
        file_path=str(out_path), crs=crs, resolution_m=abs(transform.a),
        produced_at=now, plugin_name=PLUGIN_NAME, plugin_version=PLUGIN_VERSION,
        bbox=scene.footprint,
        # max_bsi is display-only hotspot context (not fed into the hazard
        # engine's weighted score, which stays on the mean) -- higher BSI
        # means more bare soil, so "worst point" is the max, not the min.
        metadata_={
            "mean_bsi": float(np.nanmean(bsi)), "max_bsi": float(np.nanmax(bsi)),
            "max_bsi_hotspot_lat": hotspot_lat, "max_bsi_hotspot_lon": hotspot_lon,
        },
    )
    db.add(raster)
    await db.commit()
    await db.refresh(raster)
    return raster


@on_event(EventType.SCENE_SENTINEL2_INGESTED, EventType.SCENE_LANDSAT_INGESTED)
async def handle_scene_sentinel2_ingested_for_bare_soil(
    ctx, event_id: str, aoi_id: str, occurred_at: str, data: dict
) -> None:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aoi = (await db.execute(select(AOI).where(AOI.id == aoi_id))).scalar_one()
        scene = (
            await db.execute(
                select(SatelliteScene).where(SatelliteScene.scene_id == data["scene_id"], SatelliteScene.aoi_id == aoi_id)
            )
        ).scalar_one()

        raster = await run_bare_soil_index(db, aoi, scene)

        await publish_event(
            db, EventType.RASTER_BARE_SOIL_INDEX_COMPLETED,
            EventPayload(aoi_id=aoi.id, data={"scene_id": scene.scene_id, "bsi_raster_id": str(raster.id)}),
        )
