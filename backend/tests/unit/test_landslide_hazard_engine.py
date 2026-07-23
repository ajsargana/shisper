import uuid
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.plugins.glof_risk_engine.core import FactorContribution, RiskResult
from app.plugins.landslide_hazard_engine import service as landslide_service
from app.plugins.landslide_hazard_engine.service import _is_corridor_segment


def test_is_corridor_segment_true_for_segment_aoi():
    aoi = SimpleNamespace(config_snapshot={"corridor_code": "thakot_dasu_kkh", "segment_index": 3})
    assert _is_corridor_segment(aoi) is True


def test_is_corridor_segment_false_for_lake_aoi():
    aoi = SimpleNamespace(config_snapshot={"risk_thresholds": {}, "risk_weights": {}})
    assert _is_corridor_segment(aoi) is False


# ---- forecast factor gathering ----------------------------------------------
# gather_factors_forecast() must slot Open-Meteo's projected rainfall into the
# SAME rainfall_7d/monthly_rainfall_anomaly factor names gather_factors() uses
# for observed rainfall, so the live-calibrated weight/thresholds apply
# unchanged -- these tests cover that substitution, not the rainfall math
# itself (already covered in test_rainfall_analysis.py).

async def test_rainfall_factors_forecast_returns_none_pair_when_no_forecast_ingested(monkeypatch):
    monkeypatch.setattr(landslide_service, "compute_rainfall_forecast_metrics", AsyncMock(return_value=None))

    db = AsyncMock()
    aoi = SimpleNamespace(id="aoi-1")

    result = await landslide_service._rainfall_factors_forecast(db, aoi, horizon_hours=168)

    assert result == {"rainfall_7d": (None, None), "monthly_rainfall_anomaly": (None, None)}


async def test_rainfall_factors_forecast_maps_projection_onto_rainfall_7d_slot(monkeypatch):
    issued_at = datetime(2026, 7, 20, 6, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(
        landslide_service, "compute_rainfall_forecast_metrics",
        AsyncMock(return_value={
            "forecast_issued_at": issued_at, "horizon_hours": 168,
            "rainfall_forecast_mm": 42.0, "projected_monthly_anomaly_pct": 15.0,
            "climatology_available": True,
        }),
    )

    db = AsyncMock()
    aoi = SimpleNamespace(id="aoi-1")

    result = await landslide_service._rainfall_factors_forecast(db, aoi, horizon_hours=168)

    # Same shape _rainfall_factors() returns for observed rainfall -- this is
    # what lets gather_factors_forecast() reuse gather_factors()'s shared
    # _gather_factors_impl unchanged.
    assert result == {
        "rainfall_7d": (42.0, issued_at),
        "monthly_rainfall_anomaly": (15.0, issued_at),
    }


# ---- forecast soil moisture: peak, not mean ---------------------------------
# The forecast soil_moisture factor must carry the horizon PEAK saturation
# (the trigger condition), not its mean -- a sharp mid-horizon storm that
# saturates then drains must not be washed out by averaging.

def test_forecast_soil_moisture_peak_takes_max_of_hourly_blended_means():
    # Hour 2 is the wet spike; a mean would dilute it, peak must surface it.
    rows = [
        {"soil_moisture_0_to_1cm": 0.10, "soil_moisture_1_to_3cm": 0.10, "soil_moisture_3_to_9cm": 0.10},
        {"soil_moisture_0_to_1cm": 0.12, "soil_moisture_1_to_3cm": 0.10, "soil_moisture_3_to_9cm": 0.11},
        {"soil_moisture_0_to_1cm": 0.40, "soil_moisture_1_to_3cm": 0.38, "soil_moisture_3_to_9cm": 0.36},  # peak
        {"soil_moisture_0_to_1cm": 0.20, "soil_moisture_1_to_3cm": 0.18, "soil_moisture_3_to_9cm": 0.19},
    ]
    assert landslide_service._forecast_soil_moisture_peak(rows) == pytest.approx(0.38)  # (0.40+0.38+0.36)/3


def test_forecast_soil_moisture_peak_ignores_missing_layers_per_hour():
    # An hour with none of the layers (e.g. row ingested before the layers
    # were wired in) contributes nothing rather than a fabricated 0.
    rows = [
        {"temperature_2m": 5.0},  # no soil-moisture layers at all
        {"soil_moisture_0_to_1cm": 0.30, "soil_moisture_3_to_9cm": 0.20},  # partial: mean of the two present
    ]
    assert landslide_service._forecast_soil_moisture_peak(rows) == 0.25


def test_forecast_soil_moisture_peak_returns_none_when_no_layers_present():
    rows = [{"temperature_2m": 5.0}, {"precipitation": 1.0}]
    assert landslide_service._forecast_soil_moisture_peak(rows) is None


def test_forecast_soil_moisture_peak_returns_none_on_empty():
    assert landslide_service._forecast_soil_moisture_peak([]) is None


# ---- forecast persistence / events ------------------------------------------
# recalc_landslide_hazard_forecast() must persist its own RiskAssessment row
# tagged kind="forecast" (never mixed into the nowcast history the nowcast
# alerting compares against) and publish the FORECAST-specific event pair.

class _ScalarResult:
    def __init__(self, value):
        self._value = value

    def scalar_one_or_none(self):
        return self._value


async def test_recalc_landslide_hazard_forecast_persists_forecast_kind_and_horizon(monkeypatch):
    aoi = SimpleNamespace(id=uuid.uuid4(), config_snapshot={"landslide_hazard_level_cutoffs": {}})

    monkeypatch.setattr(landslide_service, "gather_factors_forecast", AsyncMock(return_value=[]))
    fake_result = RiskResult(
        overall_score=72.0, confidence_pct=80.0, risk_level="high",
        contributions=[
            FactorContribution(
                name="rainfall_7d", available=True, raw_value=42.0, normalized_score=0.8,
                weight=0.2, weighted_contribution=0.16, data_source="computed", notes=None, as_of=None,
            )
        ],
    )
    monkeypatch.setattr(landslide_service, "compute_risk_score", lambda factors, cutoffs: fake_result)
    # Snowmelt/rain-on-snow is exercised in test_snowmelt.py; skip it here so
    # the blanket db.execute mock isn't misread as an elevation lookup.
    monkeypatch.setattr(landslide_service, "_segment_elevation_m", AsyncMock(return_value=None))

    published = []

    async def fake_publish_event(db, event_type, payload):
        published.append((event_type, payload))
        return SimpleNamespace(id="event-1")

    monkeypatch.setattr(landslide_service, "publish_event", fake_publish_event)

    db = AsyncMock()
    # No prior forecast assessment for this AOI -- first forecast ever run.
    db.execute.return_value = _ScalarResult(None)

    assessment = await landslide_service.recalc_landslide_hazard_forecast(db, aoi, horizon_hours=168)

    assert assessment.kind == "forecast"
    assert assessment.horizon_hours == 168
    assert assessment.shadow_gb_score is None
    assert assessment.risk_level == "high"

    event_types = [event_type for event_type, _ in published]
    assert landslide_service.EventType.RISK_LANDSLIDE_FORECAST_RECALCULATED in event_types
    # previous is None -> first-ever forecast counts as a threshold crossing,
    # same convention as the nowcast path's `previous is None or ...` check.
    assert landslide_service.EventType.RISK_LANDSLIDE_FORECAST_THRESHOLD_CROSSED in event_types

    alert_payload = next(
        payload for event_type, payload in published
        if event_type == landslide_service.EventType.RISK_LANDSLIDE_FORECAST_THRESHOLD_CROSSED
    )
    assert alert_payload.data["horizon_hours"] == 168
    assert alert_payload.data["lead_time_hours"] == 168


async def test_recalc_landslide_hazard_forecast_no_crossing_when_level_unchanged(monkeypatch):
    aoi = SimpleNamespace(id=uuid.uuid4(), config_snapshot={"landslide_hazard_level_cutoffs": {}})

    monkeypatch.setattr(landslide_service, "gather_factors_forecast", AsyncMock(return_value=[]))
    fake_result = RiskResult(overall_score=40.0, confidence_pct=90.0, risk_level="moderate", contributions=[])
    monkeypatch.setattr(landslide_service, "compute_risk_score", lambda factors, cutoffs: fake_result)
    monkeypatch.setattr(landslide_service, "_segment_elevation_m", AsyncMock(return_value=None))

    published = []

    async def fake_publish_event(db, event_type, payload):
        published.append((event_type, payload))
        return SimpleNamespace(id="event-1")

    monkeypatch.setattr(landslide_service, "publish_event", fake_publish_event)

    db = AsyncMock()
    previous_assessment = SimpleNamespace(risk_level="moderate")
    db.execute.return_value = _ScalarResult(previous_assessment)

    await landslide_service.recalc_landslide_hazard_forecast(db, aoi, horizon_hours=168)

    event_types = [event_type for event_type, _ in published]
    assert landslide_service.EventType.RISK_LANDSLIDE_FORECAST_RECALCULATED in event_types
    assert landslide_service.EventType.RISK_LANDSLIDE_FORECAST_THRESHOLD_CROSSED not in event_types
