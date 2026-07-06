from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models.aoi import AOI


async def active_aois_for_source(db: AsyncSession, source_key: str) -> list[AOI]:
    """Returns active AOIs whose config has `data_sources.{source_key}.enabled: true`.
    Filtering happens in Python (not a jsonb query) since the AOI table is small —
    at most a handful of lakes even at scale."""
    result = await db.execute(select(AOI).where(AOI.active.is_(True)))
    aois = result.scalars().all()
    return [
        aoi for aoi in aois
        if aoi.config_snapshot.get("data_sources", {}).get(source_key, {}).get("enabled", False)
    ]
