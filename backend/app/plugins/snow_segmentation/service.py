"""Snow cover over the whole AOI (not just the lake window — glacier/valley
snow extent matters at the landscape scale). Reacts to the same root event as
cloud_mask (SCENE_SENTINEL2_INGESTED) rather than chaining off cloud_mask's
output, since cloud_mask is deliberately scoped to the tight lake window for
water_segmentation and snow needs the full AOI boundary instead — computes
its own cloud mask over that wider extent rather than overloading one
RasterProduct to serve two different spatial windows."""

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
from geoalchemy2.shape import to_shape
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.core.raster_io import read_window, resample_to_match
from app.db.models.aoi import AOI
from app.db.models.metrics import SnowCoverMetric
from app.db.models.rasters import RasterProduct
from app.db.models.scenes import SatelliteScene
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.registry import on_event
from app.events.types import EventPayload, EventType
from app.plugins.cloud_mask.core import cloud_mask_from_scl
from app.plugins.snow_segmentation.core import compute_ndsi, snow_mask

PLUGIN_NAME = "snow_segmentation"
PLUGIN_VERSION = "0.1.0"


def _aoi_bbox(aoi: AOI) -> tuple[float, float, float, float]:
    return to_shape(aoi.boundary).bounds


def _write_raster(path: Path, array: np.ndarray, transform, crs, dtype: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=array.shape[0], width=array.shape[1],
        count=1, dtype=dtype, crs=crs, transform=transform,
    ) as dst:
        dst.write(array.astype(dtype), 1)


async def run_snow_segmentation(db: AsyncSession, aoi: AOI, scene: SatelliteScene) -> SnowCoverMetric:
    settings = get_settings()
    assets = scene.metadata_["assets"]
    bbox = _aoi_bbox(aoi)

    green, transform, crs = read_window(assets["green"], bbox)
    scl, scl_transform, scl_crs = read_window(assets["scl"], bbox)
    scl = resample_to_match(scl.astype(np.uint8), scl_transform, scl_crs, green.shape, transform, crs)
    swir16, swir_transform, swir_crs = read_window(assets["swir16"], bbox)
    # SWIR bands (B11) are native 20m like SCL; resample onto the 10m green grid.
    swir16 = resample_to_match(swir16.astype(np.float64), swir_transform, swir_crs, green.shape, transform, crs, categorical=False)

    cloud_mask = cloud_mask_from_scl(scl)
    ndsi = compute_ndsi(green, swir16)
    snow = snow_mask(ndsi, valid_mask=~cloud_mask)

    cell_area_m2 = abs(transform.a) * abs(transform.e)
    snow_area_m2 = float(snow.sum() * cell_area_m2)
    valid_area_m2 = float((~cloud_mask).sum() * cell_area_m2)
    snow_fraction_pct = 100.0 * snow_area_m2 / valid_area_m2 if valid_area_m2 > 0 else 0.0

    now = datetime.now(timezone.utc)
    out_dir = Path(settings.data_dir) / aoi.code / "sentinel2" / scene.scene_id
    _write_raster(out_dir / "snow_mask.tif", snow, transform, crs, "uint8")

    raster = RasterProduct(
        aoi_id=aoi.id, scene_id=scene.id, product_type="snow_mask",
        file_path=str(out_dir / "snow_mask.tif"), crs=crs, resolution_m=abs(transform.a),
        produced_at=now, plugin_name=PLUGIN_NAME, plugin_version=PLUGIN_VERSION,
        bbox=scene.footprint, metadata_={"cloud_fraction": float(cloud_mask.mean())},
    )
    db.add(raster)

    metric = SnowCoverMetric(
        aoi_id=aoi.id, observed_at=scene.acquired_at, snow_area_m2=snow_area_m2,
        snow_fraction_pct=snow_fraction_pct, method="ndsi_threshold_0.4",
    )
    db.add(metric)
    await db.commit()
    await db.refresh(metric)
    return metric


@on_event(EventType.SCENE_SENTINEL2_INGESTED)
async def handle_scene_sentinel2_ingested_for_snow(ctx, event_id: str, aoi_id: str, occurred_at: str, data: dict) -> None:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aoi = (await db.execute(select(AOI).where(AOI.id == aoi_id))).scalar_one()
        scene = (
            await db.execute(
                select(SatelliteScene).where(SatelliteScene.scene_id == data["scene_id"], SatelliteScene.aoi_id == aoi_id)
            )
        ).scalar_one()

        metric = await run_snow_segmentation(db, aoi, scene)

        # Raster + metric are cheap and tightly coupled here, so one handler
        # computes both and publishes both events in sequence rather than
        # splitting into two chained stages the way cloud_mask/water_segmentation/
        # lake_metrics do — nothing else needs "just the snow raster" in v1.
        await publish_event(
            db, EventType.RASTER_SNOW_SEGMENTATION_COMPLETED,
            EventPayload(aoi_id=aoi.id, data={"scene_id": scene.scene_id}),
        )
        await publish_event(
            db, EventType.METRICS_SNOW_RECALCULATED,
            EventPayload(
                aoi_id=aoi.id,
                data={"snow_cover_metric_id": str(metric.id), "snow_fraction_pct": metric.snow_fraction_pct},
            ),
        )
