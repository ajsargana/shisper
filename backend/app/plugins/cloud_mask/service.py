from datetime import datetime, timezone
from pathlib import Path

import rasterio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.geo import lake_window_bbox
from app.core.raster_io import read_window
from app.db.models.aoi import AOI
from app.db.models.rasters import RasterProduct
from app.db.models.scenes import SatelliteScene
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.registry import on_event
from app.events.types import EventPayload, EventType
from app.plugins.cloud_mask.core import cloud_mask_from_brightness, cloud_mask_from_scl

PLUGIN_NAME = "cloud_mask"
PLUGIN_VERSION = "0.1.0"


async def run_cloud_mask(db: AsyncSession, aoi: AOI, scene: SatelliteScene) -> RasterProduct:
    settings = get_settings()
    assets = scene.metadata_["assets"]
    bbox = lake_window_bbox(aoi)

    if "scl" in assets:
        scl, transform, crs = read_window(assets["scl"], bbox)
        mask = cloud_mask_from_scl(scl)
        method = "scl"
    else:
        blue, transform, crs = read_window(assets["blue"], bbox)
        mask = cloud_mask_from_brightness(blue)
        method = "brightness_fallback"

    out_dir = Path(settings.data_dir) / aoi.code / "sentinel2" / scene.scene_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cloud_mask.tif"
    with rasterio.open(
        out_path, "w", driver="GTiff", height=mask.shape[0], width=mask.shape[1],
        count=1, dtype="uint8", crs=crs, transform=transform,
    ) as dst:
        dst.write(mask.astype("uint8"), 1)

    raster = RasterProduct(
        aoi_id=aoi.id,
        scene_id=scene.id,
        product_type="cloud_mask",
        file_path=str(out_path),
        crs=crs,
        resolution_m=abs(transform.a),
        produced_at=datetime.now(timezone.utc),
        plugin_name=PLUGIN_NAME,
        plugin_version=PLUGIN_VERSION,
        bbox=scene.footprint,
        metadata_={"method": method, "cloud_fraction": float(mask.mean())},
    )
    db.add(raster)
    await db.commit()
    await db.refresh(raster)
    return raster


@on_event(EventType.SCENE_SENTINEL2_INGESTED)
async def handle_scene_sentinel2_ingested(ctx, event_id: str, aoi_id: str, occurred_at: str, data: dict) -> None:
    """arq handler: reconstructs DB context from the event payload (arq jobs
    only carry serializable kwargs, not live ORM objects) and runs the plugin."""
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aoi = (await db.execute(select(AOI).where(AOI.id == aoi_id))).scalar_one()
        if "lake_seed_point" not in aoi.config_snapshot:
            # Not a lake AOI (e.g. a corridor segment) -- cloud_mask's window
            # is defined around a lake seed point, a concept this AOI type
            # doesn't have. water_segmentation (which needs this raster) is
            # GLOF-specific and not relevant to non-lake AOIs either.
            return
        scene = (
            await db.execute(
                select(SatelliteScene).where(SatelliteScene.scene_id == data["scene_id"], SatelliteScene.aoi_id == aoi_id)
            )
        ).scalar_one()

        raster = await run_cloud_mask(db, aoi, scene)

        await publish_event(
            db, EventType.RASTER_CLOUD_MASK_COMPLETED,
            EventPayload(
                aoi_id=aoi.id,
                data={"scene_id": scene.scene_id, "cloud_mask_raster_id": str(raster.id)},
            ),
        )
