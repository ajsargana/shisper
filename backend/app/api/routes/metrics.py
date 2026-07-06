from datetime import datetime

from fastapi import APIRouter, HTTPException, Query
from geoalchemy2.shape import to_shape
from shapely.geometry import mapping
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import DbSession
from app.db.models.aoi import AOI
from app.db.models.metrics import LakeMetric
from app.db.models.vectors import VectorFeature

router = APIRouter(prefix="/aois/{code}", tags=["metrics"])


async def _get_aoi(db: AsyncSession, code: str) -> AOI:
    aoi = (await db.execute(select(AOI).where(AOI.code == code))).scalar_one_or_none()
    if aoi is None:
        raise HTTPException(status_code=404, detail=f"AOI '{code}' not found")
    return aoi


@router.get("/lake-metrics")
async def lake_metrics(code: str, db: DbSession, limit: int = 500) -> list[dict]:
    aoi = await _get_aoi(db, code)
    result = await db.execute(
        select(LakeMetric).where(LakeMetric.aoi_id == aoi.id).order_by(LakeMetric.observed_at.asc()).limit(limit)
    )
    return [
        {
            "observed_at": m.observed_at.isoformat(),
            "area_m2": m.area_m2,
            "perimeter_m": m.perimeter_m,
            "volume_m3_estimate": m.volume_m3_estimate,
            "area_change_pct_7d": m.area_change_pct_7d,
            "area_change_pct_30d": m.area_change_pct_30d,
        }
        for m in result.scalars().all()
    ]


@router.get("/lake-extent")
async def lake_extent(code: str, db: DbSession, at: str | None = Query(default=None)) -> dict:
    """GeoJSON Feature for the lake_extent polygon closest to `at` (ISO
    timestamp), or the most recent one if `at` is omitted — this is what the
    Cesium viewer's timeline slider drives."""
    aoi = await _get_aoi(db, code)

    query = select(VectorFeature).where(
        VectorFeature.aoi_id == aoi.id, VectorFeature.feature_type == "lake_extent"
    )
    if at is not None:
        try:
            target = datetime.fromisoformat(at)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=f"invalid 'at' timestamp: {at}") from e
        query = query.order_by(func.abs(func.extract("epoch", VectorFeature.valid_time - target)))
    else:
        query = query.order_by(VectorFeature.valid_time.desc())

    feature = (await db.execute(query.limit(1))).scalar_one_or_none()
    if feature is None:
        raise HTTPException(status_code=404, detail=f"No lake_extent feature yet for AOI '{code}'")

    return {
        "type": "Feature",
        "geometry": mapping(to_shape(feature.geom)),
        "properties": {
            "valid_time": feature.valid_time.isoformat(),
            "area_m2": feature.area_m2,
            "perimeter_m": feature.perimeter_m,
        },
    }


@router.get("/vector-features")
async def vector_features(code: str, db: DbSession, feature_type: str | None = Query(default=None)) -> dict:
    """GeoJSON FeatureCollection of the latest feature of each requested
    type — used by the viewer for one-off/rarely-updated overlays like the
    DEM-derived watershed boundary and stream network, as opposed to
    /lake-extent's time-indexed lookup."""
    aoi = await _get_aoi(db, code)

    query = select(VectorFeature).where(VectorFeature.aoi_id == aoi.id)
    if feature_type is not None:
        query = query.where(VectorFeature.feature_type == feature_type)
    query = query.order_by(VectorFeature.valid_time.desc())

    features = (await db.execute(query)).scalars().all()

    seen_types: set[str] = set()
    latest_per_type = []
    for f in features:
        if f.feature_type in seen_types:
            continue
        seen_types.add(f.feature_type)
        latest_per_type.append(f)

    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": mapping(to_shape(f.geom)),
                "properties": {
                    "feature_type": f.feature_type,
                    "valid_time": f.valid_time.isoformat(),
                    "area_m2": f.area_m2,
                    "perimeter_m": f.perimeter_m,
                },
            }
            for f in latest_per_type
        ],
    }
