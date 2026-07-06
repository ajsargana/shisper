from datetime import datetime, timedelta, timezone

from geoalchemy2.shape import from_shape, to_shape
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.aoi import AOI
from app.db.models.metrics import LakeMetric
from app.db.models.vectors import VectorFeature
from app.db.session import get_sessionmaker
from app.events.bus import publish_event
from app.events.registry import on_event
from app.events.types import EventPayload, EventType
from app.plugins.lake_metrics.core import estimate_volume_m3, pct_change

PLUGIN_NAME = "lake_metrics"
PLUGIN_VERSION = "0.1.0"


async def _closest_metric_before(db: AsyncSession, aoi_id, before: datetime, max_age: timedelta) -> LakeMetric | None:
    window_start = before - max_age
    result = await db.execute(
        select(LakeMetric)
        .where(LakeMetric.aoi_id == aoi_id, LakeMetric.observed_at >= window_start, LakeMetric.observed_at < before)
        .order_by(LakeMetric.observed_at.asc())
        .limit(1)
    )
    return result.scalar_one_or_none()


async def recalc_lake_metrics(db: AsyncSession, aoi: AOI, lake_feature: VectorFeature) -> LakeMetric:
    centroid = to_shape(lake_feature.geom).centroid

    metric_7d = await _closest_metric_before(db, aoi.id, lake_feature.valid_time, timedelta(days=7))
    metric_30d = await _closest_metric_before(db, aoi.id, lake_feature.valid_time, timedelta(days=30))

    metric = LakeMetric(
        aoi_id=aoi.id,
        observed_at=lake_feature.valid_time,
        area_m2=lake_feature.area_m2,
        perimeter_m=lake_feature.perimeter_m,
        centroid=from_shape(centroid, srid=4326),
        volume_m3_estimate=estimate_volume_m3(lake_feature.area_m2),
        area_change_pct_7d=pct_change(lake_feature.area_m2, metric_7d.area_m2 if metric_7d else None),
        area_change_pct_30d=pct_change(lake_feature.area_m2, metric_30d.area_m2 if metric_30d else None),
        source_vector_feature_id=lake_feature.id,
        method="ndwi_otsu_area_volume_scaling",
    )
    db.add(metric)
    await db.commit()
    await db.refresh(metric)
    return metric


@on_event(EventType.RASTER_WATER_SEGMENTATION_COMPLETED)
async def handle_water_segmentation_completed(ctx, event_id: str, aoi_id: str, occurred_at: str, data: dict) -> None:
    sessionmaker = get_sessionmaker()
    async with sessionmaker() as db:
        aoi = (await db.execute(select(AOI).where(AOI.id == aoi_id))).scalar_one()
        lake_feature = (
            await db.execute(select(VectorFeature).where(VectorFeature.id == data["lake_extent_feature_id"]))
        ).scalar_one()

        metric = await recalc_lake_metrics(db, aoi, lake_feature)

        await publish_event(
            db, EventType.METRICS_LAKE_RECALCULATED,
            EventPayload(
                aoi_id=aoi.id,
                data={
                    "lake_metric_id": str(metric.id),
                    "area_m2": metric.area_m2,
                    "volume_m3_estimate": metric.volume_m3_estimate,
                    "area_change_pct_7d": metric.area_change_pct_7d,
                },
            ),
        )
