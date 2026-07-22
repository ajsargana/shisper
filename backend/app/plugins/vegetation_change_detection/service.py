"""Compares the just-produced NDVI raster (from vegetation_index) against
the AOI's previous one (by produced_at) and writes an ndvi_change raster.
Skips gracefully if there is no prior NDVI raster yet (first observation for
this AOI) -- nothing to diff against, matching change_detection's pattern
for the lake's water-mask diffing."""

from datetime import datetime, timezone
from pathlib import Path

import rasterio
import rasterio.transform
from pyproj import Transformer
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
from app.plugins.vegetation_change_detection.core import change_summary, classify_change, ndvi_difference

PLUGIN_NAME = "vegetation_change_detection"
PLUGIN_VERSION = "0.1.0"


async def run_vegetation_change_detection(
    db: AsyncSession, aoi: AOI, scene: SatelliteScene, current_ndvi_raster: RasterProduct
) -> RasterProduct | None:
    previous = (
        await db.execute(
            select(RasterProduct)
            .where(
                RasterProduct.aoi_id == aoi.id,
                RasterProduct.product_type == "ndvi",
                RasterProduct.id != current_ndvi_raster.id,
                RasterProduct.produced_at < current_ndvi_raster.produced_at,
            )
            .order_by(RasterProduct.produced_at.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    if previous is None:
        return None

    with rasterio.open(previous.file_path) as src:
        prev_ndvi = src.read(1)
    with rasterio.open(current_ndvi_raster.file_path) as src:
        curr_ndvi = src.read(1)
        transform, crs = src.transform, src.crs

    n, m = min(prev_ndvi.shape[0], curr_ndvi.shape[0]), min(prev_ndvi.shape[1], curr_ndvi.shape[1])
    prev_ndvi, curr_ndvi = prev_ndvi[:n, :m], curr_ndvi[:n, :m]

    diff = ndvi_difference(prev_ndvi, curr_ndvi)
    change = classify_change(diff)
    cell_area_m2 = abs(transform.a) * abs(transform.e)
    summary = change_summary(diff, change, cell_area_m2)

    # Real location of the hotspot pixel found above, not just its value --
    # display-only, never fed into the hazard engine's weighted score.
    pixel = summary.pop("min_ndvi_change_pixel")
    if pixel is not None:
        row, col = pixel
        x, y = rasterio.transform.xy(transform, row, col)
        to_wgs84 = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = to_wgs84.transform(x, y)
        summary["min_ndvi_hotspot_lat"] = lat
        summary["min_ndvi_hotspot_lon"] = lon

    settings = get_settings()
    now = datetime.now(timezone.utc)
    out_dir = Path(settings.data_dir) / aoi.code / "sentinel2" / scene.scene_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ndvi_change.tif"
    with rasterio.open(
        out_path, "w", driver="GTiff", height=diff.shape[0], width=diff.shape[1],
        count=1, dtype="float64", crs=crs, transform=transform,
    ) as dst:
        dst.write(diff, 1)

    raster = RasterProduct(
        aoi_id=aoi.id, scene_id=scene.id, product_type="ndvi_change",
        file_path=str(out_path), crs=str(crs), resolution_m=abs(transform.a),
        produced_at=now, plugin_name=PLUGIN_NAME, plugin_version=PLUGIN_VERSION,
        bbox=current_ndvi_raster.bbox,
        metadata_={**summary, "compared_to_raster_id": str(previous.id)},
    )
    db.add(raster)
    await db.commit()
    await db.refresh(raster)
    return raster


@on_event(EventType.RASTER_VEGETATION_INDEX_COMPLETED)
async def handle_vegetation_index_completed_for_change(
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
        ndvi_raster = (
            await db.execute(select(RasterProduct).where(RasterProduct.id == data["ndvi_raster_id"]))
        ).scalar_one()

        change_raster = await run_vegetation_change_detection(db, aoi, scene, ndvi_raster)

        if change_raster is not None:
            await publish_event(
                db, EventType.RASTER_VEGETATION_CHANGE_COMPLETED,
                EventPayload(
                    aoi_id=aoi.id,
                    data={"scene_id": scene.scene_id, "ndvi_change_raster_id": str(change_raster.id)},
                ),
            )
