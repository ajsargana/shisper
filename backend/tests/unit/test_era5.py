import sys
import types
from datetime import date, datetime, timedelta, timezone

import h5py
import numpy as np
import pytest

from app.ingestion import era5
from app.ingestion.era5 import (
    LATENCY_DAYS,
    _extract_daily_temperature_c,
    _extract_daily_temperatures_c_multi,
    _fetch_era5_month,
    _months_between,
)

KELVIN_OFFSET = 273.15


def _write_fixture(path, lats, lons, t2m_kelvin_by_time):
    """Matches the real ERA5 single-levels structure verified live:
    t2m shaped (time, lat, lon), values in Kelvin, NaN fill value."""
    with h5py.File(path, "w") as f:
        f.create_dataset("latitude", data=np.array(lats, dtype=np.float64))
        f.create_dataset("longitude", data=np.array(lons, dtype=np.float64))
        f.create_dataset("t2m", data=np.array(t2m_kelvin_by_time, dtype=np.float32))


def test_extract_daily_temperature_computes_real_min_max_mean_in_celsius(tmp_path):
    path = tmp_path / "fixture.nc"
    lats = [35.25, 35.0, 34.75]
    lons = [73.0, 73.25]
    # 4 times, each a (3,2) lat/lon grid; nearest to (35.0, 73.0) is [1, 0] each time.
    t2m = [
        np.full((3, 2), 280.0), np.full((3, 2), 290.0),
        np.full((3, 2), 295.0), np.full((3, 2), 285.0),
    ]
    t2m[0][1, 0] = 275.0  # 1.85 C
    t2m[1][1, 0] = 295.0  # 21.85 C
    t2m[2][1, 0] = 300.0  # 26.85 C
    t2m[3][1, 0] = 280.0  # 6.85 C
    _write_fixture(path, lats, lons, t2m)

    stats = _extract_daily_temperature_c(path, lat=35.0, lon=73.0)
    assert stats["min_c"] == pytest.approx(275.0 - KELVIN_OFFSET)
    assert stats["max_c"] == pytest.approx(300.0 - KELVIN_OFFSET)
    assert stats["freeze_thaw_cycle"] is False  # all values above freezing


def test_extract_daily_temperature_detects_freeze_thaw_cycle(tmp_path):
    path = tmp_path / "fixture.nc"
    lats = [35.0]
    lons = [73.0]
    # One grid cell, 4 times: min below 0C, max above 0C -> real freeze-thaw cycle.
    t2m = [
        np.array([[270.0]]),  # -3.15 C
        np.array([[280.0]]),  # 6.85 C
        np.array([[276.0]]),  # 2.85 C
        np.array([[268.0]]),  # -5.15 C
    ]
    _write_fixture(path, lats, lons, t2m)

    stats = _extract_daily_temperature_c(path, lat=35.0, lon=73.0)
    assert stats["freeze_thaw_cycle"] is True
    assert stats["min_c"] < 0 < stats["max_c"]


def test_extract_daily_temperature_no_cycle_when_always_below_freezing(tmp_path):
    path = tmp_path / "fixture.nc"
    lats = [35.0]
    lons = [73.0]
    t2m = [np.array([[260.0]]), np.array([[262.0]]), np.array([[261.0]]), np.array([[259.0]])]
    _write_fixture(path, lats, lons, t2m)

    stats = _extract_daily_temperature_c(path, lat=35.0, lon=73.0)
    assert stats["freeze_thaw_cycle"] is False
    assert stats["max_c"] < 0


# ---- _months_between --------------------------------------------------------

def test_months_between_single_month():
    assert _months_between(date(2017, 2, 5), date(2017, 2, 20)) == [(2017, 2)]


def test_months_between_spans_year_boundary():
    assert _months_between(date(2016, 12, 15), date(2017, 2, 3)) == [
        (2016, 12), (2017, 1), (2017, 2),
    ]


def test_months_between_matches_real_90_day_lookback():
    # The actual THAWING_INDEX_LOOKBACK_DAYS=90 window ending the day before
    # a real historical event -- should span 3-4 real calendar months, never
    # the full 90 individual days this replaces.
    event_date = date(2017, 2, 12)
    window_start = event_date - timedelta(days=90)
    window_end = event_date - timedelta(days=1)
    months = _months_between(window_start, window_end)
    assert months == [(2016, 11), (2016, 12), (2017, 1), (2017, 2)]
    assert len(months) <= 4


# ---- _extract_daily_temperatures_c_multi -------------------------------------

def _write_multi_day_fixture(path, lats, lons, days_kelvin: dict):
    """days_kelvin: {date: [4 real epoch-second valid_times' t2m values in K]}
    -- matches the real batched-month structure verified live: one combined
    t2m array (time, lat, lon) with a parallel `valid_time` (seconds since
    1970-01-01) array, not one file per day."""
    all_times_s = []
    all_t2m = []
    for day, kelvin_values in days_kelvin.items():
        base = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
        for hour, k in zip((0, 6, 12, 18), kelvin_values):
            all_times_s.append(int((base + timedelta(hours=hour)).timestamp()))
            all_t2m.append(np.full((len(lats), len(lons)), k, dtype=np.float32))
    t2m_array = (
        np.array(all_t2m, dtype=np.float32)
        if all_t2m
        else np.empty((0, len(lats), len(lons)), dtype=np.float32)
    )
    with h5py.File(path, "w") as f:
        f.create_dataset("latitude", data=np.array(lats, dtype=np.float64))
        f.create_dataset("longitude", data=np.array(lons, dtype=np.float64))
        f.create_dataset("t2m", data=t2m_array)
        f.create_dataset("valid_time", data=np.array(all_times_s, dtype=np.int64))


def test_extract_daily_temperatures_multi_buckets_by_real_calendar_date(tmp_path):
    path = tmp_path / "month.nc"
    days = {
        date(2017, 1, 30): [270.0, 280.0, 285.0, 272.0],  # freeze-thaw cycle
        date(2017, 1, 31): [290.0, 295.0, 300.0, 292.0],  # never freezes
    }
    _write_multi_day_fixture(path, lats=[35.0], lons=[73.0], days_kelvin=days)

    result = _extract_daily_temperatures_c_multi(path, lat=35.0, lon=73.0)

    assert set(result.keys()) == {date(2017, 1, 30), date(2017, 1, 31)}
    assert result[date(2017, 1, 30)]["freeze_thaw_cycle"] is True
    assert result[date(2017, 1, 30)]["min_c"] == pytest.approx(270.0 - KELVIN_OFFSET)
    assert result[date(2017, 1, 31)]["freeze_thaw_cycle"] is False
    assert result[date(2017, 1, 31)]["mean_c"] == pytest.approx(
        (290.0 + 295.0 + 300.0 + 292.0) / 4 - KELVIN_OFFSET
    )


def test_extract_daily_temperatures_multi_empty_file_returns_empty_dict(tmp_path):
    path = tmp_path / "empty.nc"
    _write_multi_day_fixture(path, lats=[35.0], lons=[73.0], days_kelvin={})
    assert _extract_daily_temperatures_c_multi(path, lat=35.0, lon=73.0) == {}


# ---- _fetch_era5_month --------------------------------------------------------

class _FakeResult:
    def __init__(self, sink: dict):
        self._sink = sink

    def download(self, path):
        self._sink["downloaded_to"] = path


class _FakeClient:
    def __init__(self, requests: list, sink: dict, **kwargs):
        self._requests = requests
        self._sink = sink

    def retrieve(self, dataset, params):
        self._requests.append((dataset, params))
        return _FakeResult(self._sink)


def _install_fake_cdsapi(monkeypatch, requests: list, sink: dict):
    fake_module = types.SimpleNamespace(Client=lambda **kw: _FakeClient(requests, sink, **kw))
    monkeypatch.setitem(sys.modules, "cdsapi", fake_module)


def test_fetch_era5_month_requests_full_month_for_a_past_month(monkeypatch, tmp_path):
    requests: list = []
    sink: dict = {}
    _install_fake_cdsapi(monkeypatch, requests, sink)

    out_path = tmp_path / "grid_2017-02.nc"
    _fetch_era5_month(35.0, 73.0, 2017, 2, out_path)

    assert len(requests) == 1
    _dataset, params = requests[0]
    assert params["year"] == "2017"
    assert params["month"] == "02"
    assert params["day"] == [f"{d:02d}" for d in range(1, 29)]  # 2017 is not a leap year
    assert sink["downloaded_to"] == str(out_path)


def test_fetch_era5_month_caps_current_month_at_publication_latency(monkeypatch, tmp_path):
    requests: list = []
    sink: dict = {}
    _install_fake_cdsapi(monkeypatch, requests, sink)
    now = datetime(2026, 7, 17, tzinfo=timezone.utc)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(era5, "datetime", _FixedDatetime)

    _fetch_era5_month(35.0, 73.0, 2026, 7, tmp_path / "current.nc")

    expected_last_day = (now - timedelta(days=LATENCY_DAYS)).day
    _dataset, params = requests[0]
    assert params["day"] == [f"{d:02d}" for d in range(1, expected_last_day + 1)]


def test_fetch_era5_month_raises_when_no_days_published_yet(monkeypatch, tmp_path):
    requests: list = []
    sink: dict = {}
    _install_fake_cdsapi(monkeypatch, requests, sink)
    # "Now" is the 2nd of the month, latency is 5 days -> zero real published
    # days in this month yet.
    now = datetime(2026, 7, 2, tzinfo=timezone.utc)

    class _FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(era5, "datetime", _FixedDatetime)

    with pytest.raises(ValueError):
        _fetch_era5_month(35.0, 73.0, 2026, 7, tmp_path / "current.nc")
    assert requests == []
