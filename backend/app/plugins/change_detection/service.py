"""Compares the just-produced water_mask against the AOI's previous one (by
produced_at) and writes a change_mask raster. Skips gracefully if there is no
prior water_mask yet (first observation for this AOI) — nothing to diff
against."""

from datetime import datetime, timezone
from pathlib import Path

import rasterio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.db.models.rasters import RasterProduct
from app.db.models.scenes import SatelliteScene
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.registry import on_event
from app.events.types import EventPayload, EventType
from app.plugins.change_detection.core import change_summary, diff_masks

PLUGIN_NAME = "change_detection"
PLUGIN_VERSION = "0.1.0"


async def run_change_detection(
    db: AsyncSession, aoi: AOI, scene: SatelliteScene, current_water_mask_raster: RasterProduct
) -> RasterProduct | None:
    previous = (
        await db.execute(
            select(RasterProduct)
            .where(
                RasterProduct.aoi_id == aoi.id,
                RasterProduct.product_type == "water_mask",
                RasterProduct.id != current_water_mask_raster.id,
                RasterProduct.produced_at < current_water_mask_raster.produced_at,
            )
            .order_by(RasterProduct.produced_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if previous is None:
        return None

    with rasterio.open(previous.file_path) as src:
        prev_mask = src.read(1).astype(bool)
        transform, crs = src.transform, src.crs
    with rasterio.open(current_water_mask_raster.file_path) as src:
        curr_mask = src.read(1).astype(bool)

    n, m = min(prev_mask.shape[0], curr_mask.shape[0]), min(prev_mask.shape[1], curr_mask.shape[1])
    prev_mask, curr_mask = prev_mask[:n, :m], curr_mask[:n, :m]

    change = diff_masks(prev_mask, curr_mask)
    cell_area_m2 = abs(transform.a) * abs(transform.e)
    summary = change_summary(change, cell_area_m2)

    settings = get_settings()
    now = datetime.now(timezone.utc)
    out_dir = Path(settings.data_dir) / aoi.code / "sentinel2" / scene.scene_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "change_mask.tif"
    with rasterio.open(
        out_path, "w", driver="GTiff", height=change.shape[0], width=change.shape[1],
        count=1, dtype="uint8", crs=crs, transform=transform,
    ) as dst:
        dst.write(change, 1)

    raster = RasterProduct(
        aoi_id=aoi.id, scene_id=scene.id, product_type="change_mask",
        file_path=str(out_path), crs=str(crs), resolution_m=abs(transform.a),
        produced_at=now, plugin_name=PLUGIN_NAME, plugin_version=PLUGIN_VERSION,
        bbox=current_water_mask_raster.bbox,
        metadata_={**summary, "compared_to_raster_id": str(previous.id)},
    )
    db.add(raster)
    await db.commit()
    await db.refresh(raster)
    return raster


@on_event(EventType.RASTER_WATER_SEGMENTATION_COMPLETED)
async def handle_water_segmentation_completed_for_change(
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
        water_mask_raster = (
            await db.execute(select(RasterProduct).where(RasterProduct.id == data["water_mask_raster_id"]))
        ).scalar_one()

        change_raster = await run_change_detection(db, aoi, scene, water_mask_raster)

        if change_raster is not None:
            await publish_event(
                db, EventType.RASTER_CHANGE_DETECTION_COMPLETED,
                EventPayload(
                    aoi_id=aoi.id,
                    data={"scene_id": scene.scene_id, "change_mask_raster_id": str(change_raster.id)},
                ),
            )
