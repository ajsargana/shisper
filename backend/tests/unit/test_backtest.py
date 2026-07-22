import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from app.plugins.landslide_hazard_engine import backtest as bt

EVENT_DATE = datetime(2017, 2, 12, tzinfo=timezone.utc)


async def _run_sync(fn, *a, **kw):
    """Stand-in for asyncio.to_thread that stays awaitable (a real coroutine
    function), unlike a plain lambda -- `await asyncio.to_thread(...)` needs
    something awaitable back, and a bare `fn(*a, **kw)` return value isn't one."""
    return fn(*a, **kw)


# ---- _run_with_hard_timeout --------------------------------------------------
# Real subprocess tests, not mocked -- these exist specifically because the
# previous `asyncio.wait_for(asyncio.to_thread(...))` timeout was live-verified
# to NOT recover from a real hang (a stuck earthaccess call blocked a thread
# for 60+ minutes with zero CPU growth, past its 90s timeout, silently). Only
# a real OS-level process.terminate() proved to actually recover, so these
# tests exercise the real mechanism rather than mocking it away.
# Helpers must be module-level (not nested) -- the spawn context pickles
# functions by import reference, and a closure/local function can't be pickled.

def _add(a, b):
    return a + b


def _raise_value_error():
    raise ValueError("boom")


def _sleep_forever():
    time.sleep(3600)


def test_run_with_hard_timeout_returns_value_on_success():
    assert bt._run_with_hard_timeout(_add, (2, 3), timeout_s=10) == 5


def test_run_with_hard_timeout_returns_none_when_worker_raises():
    assert bt._run_with_hard_timeout(_raise_value_error, (), timeout_s=10) is None


def test_run_with_hard_timeout_kills_and_returns_none_on_real_hang():
    start = time.monotonic()
    result = bt._run_with_hard_timeout(_sleep_forever, (), timeout_s=1.5)
    elapsed = time.monotonic() - start

    assert result is None
    assert elapsed < 10  # real proof the subprocess was killed, not waited out for the full 3600s


# ---- _fetch_smap_value_for_day -----------------------------------------------
# Plain-function tests (run in-process, not via the subprocess) -- these cover
# the open/extract/close logic; the subprocess mechanics are covered above.

def test_fetch_smap_value_for_day_returns_none_when_no_granule(monkeypatch):
    monkeypatch.setattr(bt, "_search_and_open_day", lambda day, bbox: None)
    assert bt._fetch_smap_value_for_day(EVENT_DATE, (0, 0, 1, 1), 35.0, 73.0) is None


def test_fetch_smap_value_for_day_closes_file_and_returns_value(monkeypatch):
    day_file = MagicMock()  # stands in for the real h5py.File handle -- needs a real .close()
    monkeypatch.setattr(bt, "_search_and_open_day", lambda day, bbox: day_file)
    monkeypatch.setattr(bt, "_extract_from_open_day", lambda f, lat, lon: 0.33 if f is day_file else None)

    value = bt._fetch_smap_value_for_day(EVENT_DATE, (0, 0, 1, 1), 35.0, 73.0)

    assert value == pytest.approx(0.33)
    day_file.close.assert_called_once()


def test_fetch_smap_value_for_day_closes_file_even_if_extract_raises(monkeypatch):
    day_file = MagicMock()
    monkeypatch.setattr(bt, "_search_and_open_day", lambda day, bbox: day_file)

    def raising_extract(f, lat, lon):
        raise ValueError("corrupt read")

    monkeypatch.setattr(bt, "_extract_from_open_day", raising_extract)

    with pytest.raises(ValueError):
        bt._fetch_smap_value_for_day(EVENT_DATE, (0, 0, 1, 1), 35.0, 73.0)
    day_file.close.assert_called_once()


# ---- _historical_soil_moisture -----------------------------------------------
# These mock `_run_with_hard_timeout` itself -- the day-loop/orchestration
# logic is what's under test here, not the subprocess mechanism (covered above).

async def test_historical_soil_moisture_returns_first_real_value_walking_backward(monkeypatch):
    """event_date itself has no coverage; event_date - 1 day does -- confirms
    the search walks backward from event_date (not forward, not from now())."""
    seen_days = []

    def fake_hard_timeout(fn, args, timeout_s):
        day = args[0]
        seen_days.append(day)
        return 0.27 if day.day == EVENT_DATE.day - 1 else None

    monkeypatch.setattr(bt.asyncio, "to_thread", _run_sync)
    monkeypatch.setattr(bt, "_run_with_hard_timeout", fake_hard_timeout)

    value, source = await bt._historical_soil_moisture(35.0, 73.0, EVENT_DATE)
    assert value == pytest.approx(0.27)
    assert source == "real_smap_9km"
    assert seen_days[0].date() == EVENT_DATE.date()  # tries event_date first
    assert len(seen_days) == 2  # event_date (miss), then event_date-1 (hit)


async def test_historical_soil_moisture_falls_back_to_era5_after_exhausting_smap_lookback(monkeypatch):
    monkeypatch.setattr(bt.asyncio, "to_thread", _run_sync)
    monkeypatch.setattr(bt, "_run_with_hard_timeout", lambda fn, args, timeout_s: None)
    monkeypatch.setattr(bt, "historical_era5_soil_moisture", AsyncMock(return_value=0.19))

    value, source = await bt._historical_soil_moisture(35.0, 73.0, EVENT_DATE)
    assert value == pytest.approx(0.19)
    assert source == "real_era5_reanalysis_31km"


async def test_historical_soil_moisture_returns_none_when_both_smap_and_era5_fail(monkeypatch):
    monkeypatch.setattr(bt.asyncio, "to_thread", _run_sync)
    monkeypatch.setattr(bt, "_run_with_hard_timeout", lambda fn, args, timeout_s: None)
    monkeypatch.setattr(bt, "historical_era5_soil_moisture", AsyncMock(return_value=None))

    value, source = await bt._historical_soil_moisture(35.0, 73.0, EVENT_DATE)
    assert value is None
    assert source == "tier2_not_built"


# ---- _mean_ndvi_bsi_for_item ------------------------------------------------

def _fake_item(assets: dict):
    return SimpleNamespace(assets={k: SimpleNamespace(href=v) for k, v in assets.items()})


def test_mean_ndvi_bsi_for_item_computes_ndvi_only_without_blue_swir(monkeypatch):
    def fake_read_window(href, bbox):
        arr = {"red": np.full((2, 2), 0.1), "nir": np.full((2, 2), 0.3)}[href]
        return arr, "transform", "crs"

    monkeypatch.setattr(bt, "read_window", fake_read_window)
    item = _fake_item({"red": "red", "nir": "nir"})

    ndvi, bsi = bt._mean_ndvi_bsi_for_item(item, (0, 0, 1, 1))
    assert ndvi == pytest.approx((0.3 - 0.1) / (0.3 + 0.1))
    assert bsi is None


def test_mean_ndvi_bsi_for_item_returns_none_none_without_red_nir(monkeypatch):
    item = _fake_item({"blue": "blue"})
    ndvi, bsi = bt._mean_ndvi_bsi_for_item(item, (0, 0, 1, 1))
    assert ndvi is None
    assert bsi is None


def test_mean_ndvi_bsi_for_item_computes_bsi_when_blue_swir_present(monkeypatch):
    def fake_read_window(href, bbox):
        arr = {"red": np.full((2, 2), 0.2), "nir": np.full((2, 2), 0.4), "blue": np.full((2, 2), 0.1),
               "swir16": np.full((2, 2), 0.3)}[href]
        return arr, "transform", "crs"

    def fake_resample(arr, *a, **kw):
        return arr

    monkeypatch.setattr(bt, "read_window", fake_read_window)
    monkeypatch.setattr(bt, "resample_to_match", fake_resample)
    item = _fake_item({"red": "red", "nir": "nir", "blue": "blue", "swir16": "swir16"})

    ndvi, bsi = bt._mean_ndvi_bsi_for_item(item, (0, 0, 1, 1))
    assert ndvi is not None
    assert bsi is not None


# ---- _fetch_ndvi_bsi_for_point -----------------------------------------------
# Plain-function tests (run in-process) -- the search/diff logic; the
# subprocess mechanics are covered by the _run_with_hard_timeout tests above.

def test_fetch_ndvi_bsi_for_point_returns_none_none_when_no_scenes(monkeypatch):
    monkeypatch.setattr(bt, "search_scenes", lambda *a, **kw: [])
    result = bt._fetch_ndvi_bsi_for_point("url", (0, 0, 1, 1), 40, "2020-01-01", "2020-02-01")
    assert result == (None, None)


def test_fetch_ndvi_bsi_for_point_bsi_only_with_single_scene(monkeypatch):
    monkeypatch.setattr(bt, "search_scenes", lambda *a, **kw: ["item_current"])
    monkeypatch.setattr(bt, "_mean_ndvi_bsi_for_item", lambda item, bbox: (0.5, 0.2))

    result = bt._fetch_ndvi_bsi_for_point("url", (0, 0, 1, 1), 40, "2020-01-01", "2020-02-01")
    assert result == (None, 0.2)


def test_fetch_ndvi_bsi_for_point_diffs_current_minus_previous(monkeypatch):
    monkeypatch.setattr(bt, "search_scenes", lambda *a, **kw: ["item_current", "item_previous"])

    def fake_mean(item, bbox):
        return (0.3, 0.1) if item == "item_current" else (0.6, None)

    monkeypatch.setattr(bt, "_mean_ndvi_bsi_for_item", fake_mean)

    vegetation_loss, bare_soil_index = bt._fetch_ndvi_bsi_for_point("url", (0, 0, 1, 1), 40, "2020-01-01", "2020-02-01")
    assert bare_soil_index == pytest.approx(0.1)
    assert vegetation_loss == pytest.approx(0.3 - 0.6)  # negative -- real loss


# ---- _historical_ndvi_bsi_factors -------------------------------------------
# These mock `_run_with_hard_timeout` itself -- the arg-building/result-mapping
# is what's under test here, not the subprocess mechanism (covered above).

async def test_historical_ndvi_bsi_factors_maps_none_result_to_both_none(monkeypatch):
    monkeypatch.setattr(bt.asyncio, "to_thread", _run_sync)
    monkeypatch.setattr(bt, "_run_with_hard_timeout", lambda fn, args, timeout_s: None)
    aoi = SimpleNamespace(config_snapshot={"data_sources": {}})

    result = await bt._historical_ndvi_bsi_factors(aoi, 35.0, 73.0, EVENT_DATE)
    assert result == {"vegetation_loss": None, "bare_soil_index": None}


async def test_historical_ndvi_bsi_factors_maps_tuple_result(monkeypatch):
    monkeypatch.setattr(bt.asyncio, "to_thread", _run_sync)
    monkeypatch.setattr(bt, "_run_with_hard_timeout", lambda fn, args, timeout_s: (-0.3, 0.15))
    aoi = SimpleNamespace(config_snapshot={"data_sources": {}})

    result = await bt._historical_ndvi_bsi_factors(aoi, 35.0, 73.0, EVENT_DATE)
    assert result == {"vegetation_loss": -0.3, "bare_soil_index": 0.15}


# ---- _historical_insar_deformation ------------------------------------------

def _insar_job(reference_days_offset: int, secondary_days_offset: int, baseline: int = 12) -> SimpleNamespace:
    return SimpleNamespace(
        reference_acquired_at=EVENT_DATE + timedelta(days=reference_days_offset),
        secondary_acquired_at=EVENT_DATE + timedelta(days=secondary_days_offset),
        temporal_baseline_days=baseline,
    )


def _insar_rows(db: AsyncMock, pairs: list[tuple[SimpleNamespace, SimpleNamespace]]) -> None:
    db.execute.return_value = SimpleNamespace(all=lambda: pairs)


async def test_historical_insar_deformation_returns_value_when_job_brackets_date():
    metric = SimpleNamespace(mean_los_displacement_mm=12.5)
    job = _insar_job(-10, 10)
    db = AsyncMock()
    _insar_rows(db, [(metric, job)])

    value = await bt._historical_insar_deformation(db, "some-aoi-id", EVENT_DATE)
    assert value == pytest.approx(12.5)


async def test_historical_insar_deformation_returns_none_when_no_job_found():
    db = AsyncMock()
    _insar_rows(db, [])

    value = await bt._historical_insar_deformation(db, "some-aoi-id", EVENT_DATE)
    assert value is None


async def test_historical_insar_deformation_falls_back_to_nearest_within_tolerance():
    # No exact bracket -- job's window ends 3 days before event_date, well
    # within the default 5-day tolerance -- real regression coverage for
    # the "InSAR can be a day before" fallback.
    metric = SimpleNamespace(mean_los_displacement_mm=7.0)
    near_miss_job = _insar_job(-20, -3)
    db = AsyncMock()
    _insar_rows(db, [(metric, near_miss_job)])

    value = await bt._historical_insar_deformation(db, "some-aoi-id", EVENT_DATE)
    assert value == pytest.approx(7.0)


async def test_historical_insar_deformation_none_when_outside_tolerance():
    metric = SimpleNamespace(mean_los_displacement_mm=7.0)
    far_job = _insar_job(-30, -10)  # 10 days before event_date -- beyond the 5-day default tolerance
    db = AsyncMock()
    _insar_rows(db, [(metric, far_job)])

    value = await bt._historical_insar_deformation(db, "some-aoi-id", EVENT_DATE)
    assert value is None


async def test_historical_insar_deformation_prefers_exact_bracket_over_near_miss():
    exact_metric = SimpleNamespace(mean_los_displacement_mm=99.0)
    exact_job = _insar_job(-10, 10)
    near_miss_metric = SimpleNamespace(mean_los_displacement_mm=1.0)
    near_miss_job = _insar_job(-20, -2)
    db = AsyncMock()
    _insar_rows(db, [(near_miss_metric, near_miss_job), (exact_metric, exact_job)])

    value = await bt._historical_insar_deformation(db, "some-aoi-id", EVENT_DATE)
    assert value == pytest.approx(99.0)


async def test_historical_insar_deformation_respects_custom_tolerance():
    metric = SimpleNamespace(mean_los_displacement_mm=7.0)
    job = _insar_job(-30, -10)  # 10 days before event_date
    db = AsyncMock()
    _insar_rows(db, [(metric, job)])

    assert await bt._historical_insar_deformation(db, "some-aoi-id", EVENT_DATE, date_tolerance_days=15) == pytest.approx(7.0)
    _insar_rows(db, [(metric, job)])
    assert await bt._historical_insar_deformation(db, "some-aoi-id", EVENT_DATE, date_tolerance_days=2) is None


# ---- summarize_backtest_results ---------------------------------------------

def _scored(flagged: bool, **overrides) -> dict:
    row = {"skipped": False, "flagged_elevated_or_above": flagged, "title": "t", "event_date": "2020-01-01", "segment_code": "seg", "resimulated_risk_level": "elevated" if flagged else "moderate", "resimulated_score": 50.0}
    row.update(overrides)
    return row


def test_summarize_backtest_results_computes_recall_and_missed_events():
    results = [_scored(True), _scored(False), {"skipped": True, "title": "no date", "event_id": "x"}]
    summary = bt.summarize_backtest_results(results, total_events=3)

    assert summary["total_events"] == 3
    assert summary["scored_events"] == 2
    assert summary["skipped_events"] == 1
    assert summary["recall_elevated_or_above"] == pytest.approx(0.5)
    assert len(summary["missed_events"]) == 1
    assert summary["missed_events"][0]["title"] == "t"


def test_summarize_backtest_results_recall_none_when_nothing_scored():
    summary = bt.summarize_backtest_results([{"skipped": True, "title": "x"}], total_events=1)
    assert summary["recall_elevated_or_above"] is None


def test_summarize_backtest_results_partial_batch_recall_reflects_only_whats_scored():
    """Confirms the function works on a partial (checkpointed, not-yet-complete)
    batch the same way it works on a full one -- total_events can exceed
    len(results), matching run_backtest_checkpointed.py's resumable use."""
    results = [_scored(True)]
    summary = bt.summarize_backtest_results(results, total_events=11)

    assert summary["total_events"] == 11
    assert summary["scored_events"] == 1
    assert summary["recall_elevated_or_above"] == pytest.approx(1.0)


# `_historical_thaw_depth` (now `thaw_depth.historical_thaw_depth`) tests
# moved to test_thaw_depth.py -- the implementation moved to its own module
# (see thaw_depth.py's docstring for why: service.py's live scoring path
# needed to import it too, without a circular dependency on this module).
