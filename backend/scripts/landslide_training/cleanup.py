"""Purges ephemeral training-run rows. Default behavior (no --cleanup flag
in train_landslide_weights.py) leaves training AOIs in place with
`active=False` -- harmless (invisible to every production loop, see
aoi_provisioning.py's module docstring) and lets a run be re-inspected or
resumed without re-fetching. This module is only invoked when the user
explicitly asks for cleanup.

Deletes in FK-dependency order (RasterProduct/TerrainMetric reference
dem_tile_id, so DEMTile must go last). Does NOT touch the pseudo-corridor,
its scaffold segments, or fetched FaultTrace/RoadFeature/RiverFeature rows
-- those are reusable across training runs by design
(`aoi_provisioning.ensure_pseudo_corridor` is idempotent)."""

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.aoi import AOI
from app.db.models.dem import DEMTile
from app.db.models.events import EventLog
from app.db.models.geology import LithologyMetric
from app.db.models.metrics import ForestLossMetric, HydrologyAnalysisMetric, RainfallClimatology, TerrainMetric
from app.db.models.rasters import RasterProduct


async def purge_training_run(db: AsyncSession, run_id: str) -> dict:
    aoi_ids = (
        await db.execute(select(AOI.id).where(AOI.code.like(f"training_{run_id}_%")))
    ).scalars().all()
    if not aoi_ids:
        return {"run_id": run_id, "aois_deleted": 0}

    for model in (EventLog, RasterProduct, TerrainMetric, HydrologyAnalysisMetric,
                  ForestLossMetric, LithologyMetric, RainfallClimatology, DEMTile):
        await db.execute(delete(model).where(model.aoi_id.in_(aoi_ids)))

    result = await db.execute(delete(AOI).where(AOI.id.in_(aoi_ids)))
    await db.commit()
    return {"run_id": run_id, "aois_deleted": result.rowcount}
