from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import respx
from httpx import Response

from app.ingestion import soilgrids


@pytest.fixture(autouse=True)
def _reset_rate_limit_state():
    """`fetch_soilgrids_properties` paces real requests via module-level
    `_last_request_at` (shared process-wide, not per-call) -- without this
    reset, the second test in this file would trigger a real ~20s
    `asyncio.sleep` since the module state persists across tests within the
    same pytest process."""
    soilgrids._last_request_at = None
    yield
    soilgrids._last_request_at = None


def _layer(name: str, d_factor: int, mean: float) -> dict:
    return {
        "name": name,
        "unit_measure": {"d_factor": d_factor, "mapped_units": "x", "target_units": "y"},
        "depths": [{"range": {}, "label": "0-5cm", "values": {"mean": mean}}],
    }


@pytest.mark.asyncio
@respx.mock
async def test_fetch_soilgrids_properties_applies_real_d_factor_conversion():
    respx.get("https://rest.isric.org/soilgrids/v2.0/properties/query").mock(
        return_value=Response(
            200,
            json={
                "properties": {
                    "layers": [
                        _layer("clay", 10, 271),
                        _layer("sand", 10, 362),
                        _layer("silt", 10, 367),
                        _layer("soc", 10, 613),
                        _layer("bdod", 100, 115),
                    ]
                }
            },
        )
    )
    result = await soilgrids.fetch_soilgrids_properties(lat=35.0, lon=73.1)
    assert result["clay_pct"] == pytest.approx(27.1)
    assert result["sand_pct"] == pytest.approx(36.2)
    assert result["silt_pct"] == pytest.approx(36.7)
    assert result["soc_g_kg"] == pytest.approx(61.3)
    assert result["bdod_kg_dm3"] == pytest.approx(1.15)


@pytest.mark.asyncio
@respx.mock
async def test_fetch_soilgrids_properties_handles_missing_layers():
    respx.get("https://rest.isric.org/soilgrids/v2.0/properties/query").mock(
        return_value=Response(200, json={"properties": {"layers": [_layer("clay", 10, 271)]}})
    )
    result = await soilgrids.fetch_soilgrids_properties(lat=35.0, lon=73.1)
    assert result["clay_pct"] == pytest.approx(27.1)
    assert result["sand_pct"] is None
    assert result["bdod_kg_dm3"] is None


# ---- fetch_soilgrids_for_aoi idempotency ------------------------------------
# Regression coverage for a real fix: this used to always insert a fresh row,
# so a multi-pass caller re-fetching for the same AOI (the regional
# calibration's patch script, which needs a point's soil data twice) would
# trigger a real, rate-limited duplicate ISRIC request instead of reusing
# data that -- per this module's own docstring -- can't have changed anyway.

async def test_fetch_soilgrids_for_aoi_reuses_existing_row(monkeypatch):
    existing = SimpleNamespace(aoi_id="aoi-1", clay_pct=30.0)
    db = AsyncMock()
    db.execute.return_value = SimpleNamespace(scalar_one_or_none=lambda: existing)
    fetch_mock = AsyncMock()
    monkeypatch.setattr(soilgrids, "fetch_soilgrids_properties", fetch_mock)

    result = await soilgrids.fetch_soilgrids_for_aoi(db, SimpleNamespace(id="aoi-1"))

    assert result is existing
    fetch_mock.assert_not_called()
    db.add.assert_not_called()
