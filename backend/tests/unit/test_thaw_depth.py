from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

from app.plugins.landslide_hazard_engine import thaw_depth as td

EVENT_DATE = datetime(2017, 2, 12, tzinfo=timezone.utc)


async def _run_sync(fn, *a, **kw):
    """Stand-in for asyncio.to_thread that stays awaitable (a real coroutine
    function), unlike a plain lambda -- `await asyncio.to_thread(...)` needs
    an awaitable back."""
    return fn(*a, **kw)


def _mock_era5(monkeypatch, mean_c: float):
    monkeypatch.setattr(td.asyncio, "to_thread", _run_sync)
    monkeypatch.setattr(td, "_fetch_era5_month", lambda *a, **kw: None)
    # Real code does `daily_stats.update(_extract_daily_temperatures_c_multi(...))`
    # once per month the 90-day window touches -- returning the same stats
    # for every real date in the whole window on every call is harmless
    # (repeated merges of identical keys/values) and avoids needing to
    # compute which exact days belong to which of the ~3-4 months touched.
    stats = {"mean_c": mean_c, "min_c": mean_c - 5, "max_c": mean_c + 5, "freeze_thaw_cycle": False}
    all_days = {
        (EVENT_DATE - timedelta(days=offset)).date(): stats
        for offset in range(1, td.THAWING_INDEX_LOOKBACK_DAYS + 1)
    }
    monkeypatch.setattr(td, "_extract_daily_temperatures_c_multi", lambda path, lat, lon: all_days)


def _mock_soilgrids(monkeypatch, clay=30.0, sand=40.0, silt=30.0, bdod=1.4):
    monkeypatch.setattr(
        td, "fetch_soilgrids_for_aoi",
        AsyncMock(return_value=SimpleNamespace(clay_pct=clay, sand_pct=sand, silt_pct=silt, bdod_kg_dm3=bdod)),
    )


async def test_historical_thaw_depth_uses_real_smap_when_available(monkeypatch):
    _mock_era5(monkeypatch, mean_c=8.0)
    _mock_soilgrids(monkeypatch)
    db = AsyncMock()
    aoi = SimpleNamespace(id="aoi-1")
    rainfall = {"rainfall_7d": 50.0, "monthly_rainfall_anomaly": 10.0}

    depth, source, _proxy = await td.historical_thaw_depth(db, aoi, 35.0, 73.0, EVENT_DATE, rainfall, real_soil_moisture=0.25)

    assert depth is not None
    assert 0.01 <= depth <= 5.0
    assert source == "historical_era5_cds_query+real_smap"


async def test_historical_thaw_depth_falls_back_to_default_proxy_scale_without_smap(monkeypatch):
    _mock_era5(monkeypatch, mean_c=8.0)
    _mock_soilgrids(monkeypatch)
    db = AsyncMock()
    aoi = SimpleNamespace(id="aoi-1")
    rainfall = {"rainfall_7d": 50.0, "monthly_rainfall_anomaly": 10.0}

    depth, source, _proxy = await td.historical_thaw_depth(db, aoi, 35.0, 73.0, EVENT_DATE, rainfall, real_soil_moisture=None)

    assert depth is not None
    assert source == "historical_era5_cds_query+modeled_proxy_default_scale"


async def test_historical_thaw_depth_uses_fitted_proxy_scale_when_given(monkeypatch):
    _mock_era5(monkeypatch, mean_c=8.0)
    _mock_soilgrids(monkeypatch)
    db = AsyncMock()
    aoi = SimpleNamespace(id="aoi-1")
    rainfall = {"rainfall_7d": 50.0, "monthly_rainfall_anomaly": 10.0}

    depth, source, _proxy = await td.historical_thaw_depth(
        db, aoi, 35.0, 73.0, EVENT_DATE, rainfall, real_soil_moisture=None, proxy_scale=(0.3, 0.1),
    )

    assert depth is not None
    assert source == "historical_era5_cds_query+modeled_proxy_fitted_scale"


async def test_historical_thaw_depth_none_when_no_real_era5_days(monkeypatch):
    monkeypatch.setattr(td.asyncio, "to_thread", _run_sync)
    monkeypatch.setattr(td, "_fetch_era5_month", lambda *a, **kw: None)
    monkeypatch.setattr(td, "_extract_daily_temperatures_c_multi", lambda path, lat, lon: {})
    _mock_soilgrids(monkeypatch)
    db = AsyncMock()
    aoi = SimpleNamespace(id="aoi-1")

    depth, source, _proxy = await td.historical_thaw_depth(db, aoi, 35.0, 73.0, EVENT_DATE, {}, real_soil_moisture=None)

    assert depth is None
    assert source == "tier2_not_built"


async def test_historical_thaw_depth_none_when_soil_properties_incomplete(monkeypatch):
    _mock_era5(monkeypatch, mean_c=8.0)
    monkeypatch.setattr(
        td, "fetch_soilgrids_for_aoi",
        AsyncMock(return_value=SimpleNamespace(clay_pct=30.0, sand_pct=None, silt_pct=30.0, bdod_kg_dm3=1.4)),
    )
    db = AsyncMock()
    aoi = SimpleNamespace(id="aoi-1")
    rainfall = {"rainfall_7d": 50.0, "monthly_rainfall_anomaly": 10.0}

    depth, source, _proxy = await td.historical_thaw_depth(db, aoi, 35.0, 73.0, EVENT_DATE, rainfall, real_soil_moisture=0.2)

    assert depth is None
    assert source == "tier2_not_built"


async def test_historical_thaw_depth_none_when_all_temps_below_zero(monkeypatch):
    # Every day sub-zero -> thawing_index stays 0 -> nothing to thaw with.
    _mock_era5(monkeypatch, mean_c=-10.0)
    _mock_soilgrids(monkeypatch)
    db = AsyncMock()
    aoi = SimpleNamespace(id="aoi-1")
    rainfall = {"rainfall_7d": 50.0, "monthly_rainfall_anomaly": 10.0}

    depth, source, _proxy = await td.historical_thaw_depth(db, aoi, 35.0, 73.0, EVENT_DATE, rainfall, real_soil_moisture=0.2)

    assert depth is None
    assert source == "tier2_not_built"
