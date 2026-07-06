from fastapi import APIRouter, HTTPException
from geoalchemy2.shape import to_shape
from shapely.geometry import mapping
from sqlalchemy import select

from app.api.deps import DbSession
from app.db.models.aoi import AOI

router = APIRouter(prefix="/aois", tags=["aois"])


def _serialize(aoi: AOI) -> dict:
    return {
        "id": str(aoi.id),
        "code": aoi.code,
        "name": aoi.name,
        "active": aoi.active,
        "config_version": aoi.config_version,
        "boundary": mapping(to_shape(aoi.boundary)),
        "centroid": mapping(to_shape(aoi.centroid)) if aoi.centroid is not None else None,
        "config_snapshot": aoi.config_snapshot,
    }


@router.get("")
async def list_aois(db: DbSession) -> list[dict]:
    result = await db.execute(select(AOI).order_by(AOI.code))
    return [_serialize(a) for a in result.scalars().all()]


@router.get("/{code}")
async def get_aoi(code: str, db: DbSession) -> dict:
    result = await db.execute(select(AOI).where(AOI.code == code))
    aoi = result.scalar_one_or_none()
    if aoi is None:
        raise HTTPException(status_code=404, detail=f"AOI '{code}' not found")
    return _serialize(aoi)
