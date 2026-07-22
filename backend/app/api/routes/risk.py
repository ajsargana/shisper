from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException
from sqlalchemy import select

from app.api.deps import DbSession
from app.db.models.aoi import AOI
from app.db.models.risk import RiskAssessment, RiskFactorContribution

router = APIRouter(prefix="/aois/{code}/risk", tags=["risk"])


def _serialize_contribution(c: RiskFactorContribution) -> dict:
    age_hours = (
        round((datetime.now(timezone.utc) - c.as_of).total_seconds() / 3600.0, 1)
        if c.as_of is not None else None
    )
    return {
        "factor_name": c.factor_name,
        "available": c.available,
        "raw_value": c.raw_value,
        "normalized_score": c.normalized_score,
        "weight": c.weight,
        "weighted_contribution": c.weighted_contribution,
        "data_source": c.data_source,
        "notes": c.notes,
        "as_of": c.as_of.isoformat() if c.as_of is not None else None,
        "age_hours": age_hours,
    }


async def _get_aoi(db, code: str) -> AOI:
    aoi = (await db.execute(select(AOI).where(AOI.code == code))).scalar_one_or_none()
    if aoi is None:
        raise HTTPException(status_code=404, detail=f"AOI '{code}' not found")
    return aoi


def _serialize_assessment(a: RiskAssessment) -> dict:
    return {
        "id": str(a.id),
        "assessed_at": a.assessed_at.isoformat(),
        "overall_score": a.overall_score,
        "risk_level": a.risk_level,
        "confidence_pct": a.confidence_pct,
        "method_version": a.method_version,
        # Experimental Gradient Boosting second opinion -- display/comparison
        # only, never used for `risk_level` (see shadow_model.py). None
        # whenever the shadow model wasn't available or didn't have enough
        # real factor coverage for this assessment.
        "shadow_gb_score": a.shadow_gb_score,
        "kind": a.kind,
        # Lead time in hours for a "forecast" assessment; None for "nowcast".
        "horizon_hours": a.horizon_hours,
    }


@router.get("")
async def latest_risk(code: str, db: DbSession) -> dict:
    aoi = await _get_aoi(db, code)
    result = await db.execute(
        select(RiskAssessment)
        .where(RiskAssessment.aoi_id == aoi.id, RiskAssessment.kind == "nowcast")
        .order_by(RiskAssessment.assessed_at.desc())
        .limit(1)
    )
    assessment = result.scalar_one_or_none()
    if assessment is None:
        raise HTTPException(status_code=404, detail=f"No risk assessment yet for AOI '{code}'")
    return _serialize_assessment(assessment)


@router.get("/history")
async def risk_history(code: str, db: DbSession, limit: int = 100) -> list[dict]:
    aoi = await _get_aoi(db, code)
    result = await db.execute(
        select(RiskAssessment)
        .where(RiskAssessment.aoi_id == aoi.id, RiskAssessment.kind == "nowcast")
        .order_by(RiskAssessment.assessed_at.desc())
        .limit(limit)
    )
    return [_serialize_assessment(a) for a in result.scalars().all()]


@router.get("/forecast")
async def latest_risk_forecast(code: str, db: DbSession) -> dict:
    """Landslide-only (see gather_factors_forecast's docstring for why GLOF
    has no forecast counterpart) -- returns 404 for any AOI without a
    forecast assessment yet, including lake AOIs, same posture as the
    nowcast endpoints above."""
    aoi = await _get_aoi(db, code)
    result = await db.execute(
        select(RiskAssessment)
        .where(RiskAssessment.aoi_id == aoi.id, RiskAssessment.kind == "forecast")
        .order_by(RiskAssessment.assessed_at.desc())
        .limit(1)
    )
    assessment = result.scalar_one_or_none()
    if assessment is None:
        raise HTTPException(status_code=404, detail=f"No risk forecast yet for AOI '{code}'")
    return _serialize_assessment(assessment)


@router.get("/forecast/history")
async def risk_forecast_history(code: str, db: DbSession, limit: int = 100) -> list[dict]:
    aoi = await _get_aoi(db, code)
    result = await db.execute(
        select(RiskAssessment)
        .where(RiskAssessment.aoi_id == aoi.id, RiskAssessment.kind == "forecast")
        .order_by(RiskAssessment.assessed_at.desc())
        .limit(limit)
    )
    return [_serialize_assessment(a) for a in result.scalars().all()]


@router.get("/{assessment_id}/breakdown")
async def risk_breakdown(code: str, assessment_id: str, db: DbSession) -> dict:
    aoi = await _get_aoi(db, code)
    assessment = (
        await db.execute(
            select(RiskAssessment).where(RiskAssessment.id == assessment_id, RiskAssessment.aoi_id == aoi.id)
        )
    ).scalar_one_or_none()
    if assessment is None:
        raise HTTPException(status_code=404, detail="Risk assessment not found")

    contributions = (
        await db.execute(
            select(RiskFactorContribution).where(RiskFactorContribution.risk_assessment_id == assessment.id)
        )
    ).scalars().all()

    return {
        **_serialize_assessment(assessment),
        "factors": [_serialize_contribution(c) for c in contributions],
    }
