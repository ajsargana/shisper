from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from geoalchemy2.shape import to_shape
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.raster_io import read_window
from app.db.models.aoi import AOI
from app.db.models.rasters import RasterProduct
from app.db.models.scenes import SatelliteScene
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.registry import on_event
from app.events.types import EventPayload, EventType
from app.plugins.vegetation_index.core import compute_ndvi

PLUGIN_NAME = "vegetation_index"
PLUGIN_VERSION = "0.1.0"


def _aoi_bbox(aoi: AOI) -> tuple[float, float, float, float]:
    return to_shape(aoi.boundary).bounds


async def run_vegetation_index(db: AsyncSession, aoi: AOI, scene: SatelliteScene) -> RasterProduct:
    settings = get_settings()
    assets = scene.metadata_["assets"]
    bbox = _aoi_bbox(aoi)

    nir, transform, crs = read_window(assets["nir"], bbox)
    red, _, _ = read_window(assets["red"], bbox)
    n, m = min(nir.shape[0], red.shape[0]), min(nir.shape[1], red.shape[1])
    nir, red = nir[:n, :m], red[:n, :m]

    ndvi = compute_ndvi(nir, red)

    now = datetime.now(timezone.utc)
    out_dir = Path(settings.data_dir) / aoi.code / "sentinel2" / scene.scene_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "ndvi.tif"
    with rasterio.open(
        out_path, "w", driver="GTiff", height=ndvi.shape[0], width=ndvi.shape[1],
        count=1, dtype="float64", crs=crs, transform=transform,
    ) as dst:
        dst.write(ndvi, 1)

    raster = RasterProduct(
        aoi_id=aoi.id, scene_id=scene.id, product_type="ndvi",
        file_path=str(out_path), crs=crs, resolution_m=abs(transform.a),
        produced_at=now, plugin_name=PLUGIN_NAME, plugin_version=PLUGIN_VERSION,
        bbox=scene.footprint, metadata_={"mean_ndvi": float(np.nanmean(ndvi))},
    )
    db.add(raster)
    await db.commit()
    await db.refresh(raster)
    return raster


@on_event(EventType.SCENE_SENTINEL2_INGESTED, EventType.SCENE_LANDSAT_INGESTED)
async def handle_scene_sentinel2_ingested_for_vegetation(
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

        raster = await run_vegetation_index(db, aoi, scene)

        await publish_event(
            db, EventType.RASTER_VEGETATION_INDEX_COMPLETED,
            EventPayload(aoi_id=aoi.id, data={"scene_id": scene.scene_id, "ndvi_raster_id": str(raster.id)}),
        )
