import calendar
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.plugins.rainfall_analysis import service as rainfall_service
from app.plugins.rainfall_analysis.core import cumulative_precipitation_mm, monthly_anomaly_pct

NOW = datetime(2026, 7, 15, 12, 0, tzinfo=timezone.utc)


class _ScalarResult:
    def __init__(self, value):
        self._value = value

    def scalar_one_or_none(self):
        return self._value


class _RowsResult:
    def __init__(self, rows):
        self._rows = rows

    def all(self):
        return self._rows


def _obs(hours_ago: float, precip: float | None) -> tuple[datetime, float | None]:
    return (NOW - timedelta(hours=hours_ago), precip)


def test_cumulative_precipitation_sums_only_within_window():
    observations = [_obs(1, 2.0), _obs(20, 3.0), _obs(30, 100.0)]  # last one is outside a 24h window
    total = cumulative_precipitation_mm(observations, NOW - timedelta(hours=24))
    assert total == 5.0


def test_cumulative_precipitation_skips_none_values_without_treating_as_zero():
    observations = [_obs(1, 2.0), _obs(2, None), _obs(3, 1.5)]
    total = cumulative_precipitation_mm(observations, NOW - timedelta(hours=24))
    assert total == 3.5


def test_cumulative_precipitation_zero_when_no_observations_in_window():
    observations = [_obs(48, 10.0)]
    total = cumulative_precipitation_mm(observations, NOW - timedelta(hours=24))
    assert total == 0.0


def test_monthly_anomaly_positive_when_above_prorated_baseline():
    # Baseline: 100mm over a 30-day month; 15 days elapsed -> prorated 50mm.
    # Actual month-to-date is 75mm -> 50% above baseline.
    anomaly = monthly_anomaly_pct(month_to_date_mm=75.0, baseline_mean_monthly_mm=100.0, elapsed_days=15, days_in_month=30)
    assert anomaly == 50.0


def test_monthly_anomaly_negative_when_below_prorated_baseline():
    anomaly = monthly_anomaly_pct(month_to_date_mm=25.0, baseline_mean_monthly_mm=100.0, elapsed_days=15, days_in_month=30)
    assert anomaly == -50.0


def test_monthly_anomaly_none_when_baseline_is_zero():
    assert monthly_anomaly_pct(month_to_date_mm=10.0, baseline_mean_monthly_mm=0.0, elapsed_days=10, days_in_month=30) is None


def test_monthly_anomaly_none_when_days_in_month_invalid():
    assert monthly_anomaly_pct(month_to_date_mm=10.0, baseline_mean_monthly_mm=100.0, elapsed_days=10, days_in_month=0) is None


# ---- ensure_climatology anchor_date -----------------------------------------
# Regression tests for a real, confirmed bug fixed 2026-07-15: `years` was
# always [now.year-10, now.year) regardless of which historical event was
# being scored, so a 2015 event's monthly_rainfall_anomaly baseline pulled
# 2016-2025 data -- years mostly/entirely AFTER the event (future-data
# leakage), caught live while a 2015-10-26 event's calibration extraction
# fetched Open-Meteo years 2016 through 2025.

async def test_ensure_climatology_without_anchor_date_uses_current_year(monkeypatch):
    requested_years = []
    real_now_year = datetime.now(timezone.utc).year

    async def fake_fetch(lat, lon, year, month):
        requested_years.append(year)
        return 10.0

    monkeypatch.setattr(rainfall_service, "_fetch_month_total_mm", fake_fetch)

    db = AsyncMock()
    db.execute.return_value = SimpleNamespace(scalar_one_or_none=lambda: None)
    aoi = SimpleNamespace(id="aoi-1")

    await rainfall_service.ensure_climatology(db, aoi, month=10, lat=35.0, lon=74.0)

    assert requested_years == list(range(real_now_year - 10, real_now_year))


async def test_ensure_climatology_with_anchor_date_uses_anchor_year_not_now(monkeypatch):
    requested_years = []

    async def fake_fetch(lat, lon, year, month):
        requested_years.append(year)
        return 10.0

    monkeypatch.setattr(rainfall_service, "_fetch_month_total_mm", fake_fetch)

    db = AsyncMock()
    db.execute.return_value = SimpleNamespace(scalar_one_or_none=lambda: None)
    aoi = SimpleNamespace(id="aoi-1")

    historical_event = datetime(2015, 10, 26, tzinfo=timezone.utc)
    await rainfall_service.ensure_climatology(db, aoi, month=10, lat=35.0, lon=74.0, anchor_date=historical_event)

    # Must be the 10 years strictly BEFORE the 2015 event, never touching
    # 2016+ -- this is the exact case that was observed leaking live.
    assert requested_years == list(range(2005, 2015))
    assert 2015 not in requested_years
    assert all(year < 2016 for year in requested_years)


async def test_ensure_climatology_with_anchor_date_never_returns_a_cached_row_untouched(monkeypatch):
    """A row cached under a different anchor year for the same (aoi_id, month)
    must never be handed back as-is for an anchored call -- it has no
    anchor-year column, so trusting it would silently reuse the wrong
    baseline (this is the mechanism that let the bug hide: a shared segment
    AOI resimulating events from different years in the same month)."""
    async def fake_fetch(lat, lon, year, month):
        return 5.0

    monkeypatch.setattr(rainfall_service, "_fetch_month_total_mm", fake_fetch)

    stale_row = SimpleNamespace(
        mean_monthly_precip_mm=999.0, sample_year_count=10,
        computed_at=NOW - timedelta(days=1),  # well within CLIMATOLOGY_MAX_AGE_DAYS
    )
    db = AsyncMock()
    db.execute.return_value = SimpleNamespace(scalar_one_or_none=lambda: stale_row)
    aoi = SimpleNamespace(id="aoi-1")

    result = await rainfall_service.ensure_climatology(
        db, aoi, month=10, lat=35.0, lon=74.0, anchor_date=datetime(2015, 10, 26, tzinfo=timezone.utc)
    )

    # Updated in place with the freshly (correctly) computed mean, not the
    # stale 999.0 -- and no duplicate row inserted (would violate the real
    # uq_rainfall_climatology_aoi_month unique constraint).
    assert result is stale_row
    assert result.mean_monthly_precip_mm == pytest.approx(5.0)
    db.add.assert_not_called()


# ---- compute_rainfall_forecast_metrics -------------------------------------
# The forward-looking counterpart to compute_rainfall_metrics, feeding the
# landslide hazard engine's forecast scoring path. `rainfall_forecast_mm` is a
# rolling 7-day accumulation ENDING at the horizon: real observed antecedent
# rain for the elapsed part of the window plus forecast rain for the part
# still ahead. Reuses the exact same cumulative_precipitation_mm/
# monthly_anomaly_pct pure math already tested above -- these tests cover the
# new wiring, not new math.

async def test_compute_rainfall_forecast_metrics_returns_none_without_ingested_forecast():
    db = AsyncMock()
    db.execute.return_value = _ScalarResult(None)  # no WeatherForecast rows for this AOI yet
    aoi = SimpleNamespace(id="aoi-1", config_snapshot={})

    result = await rainfall_service.compute_rainfall_forecast_metrics(db, aoi, horizon_hours=168)

    assert result is None


async def test_compute_rainfall_forecast_metrics_sums_rolling_7d_window_ending_at_horizon(monkeypatch):
    monkeypatch.setattr(rainfall_service, "aoi_representative_point", lambda aoi: (35.0, 74.0))
    monkeypatch.setattr(rainfall_service, "ensure_climatology", AsyncMock(return_value=None))

    now = datetime.now(timezone.utc)
    issued_at = now - timedelta(hours=1)
    # A 24h horizon's 7-day window is now-144h .. now+24h: real observed
    # antecedent rain fills the elapsed part, forecast rain the part ahead.
    observed_lead_in = [
        SimpleNamespace(observed_at=now - timedelta(hours=100), precipitation_mm=9.0),
        SimpleNamespace(observed_at=now - timedelta(hours=50), precipitation_mm=6.0),
    ]
    forecast_tail = [
        SimpleNamespace(valid_at=now + timedelta(hours=6), precipitation_mm=4.0),
        SimpleNamespace(valid_at=now + timedelta(hours=12), precipitation_mm=None),  # missing hour -- not treated as 0
        SimpleNamespace(valid_at=now + timedelta(hours=20), precipitation_mm=6.0),
    ]

    db = AsyncMock()
    db.execute.side_effect = [
        _ScalarResult(issued_at),  # latest forecast_issued_at
        _RowsResult(observed_lead_in),  # observed antecedent rows (elapsed part of the window)
        _RowsResult(forecast_tail),  # forecast rows (part of the window still ahead)
        _RowsResult([]),  # month-to-date observed rows (unused, climatology is None)
        _RowsResult(forecast_tail),  # forecast-within-month rows (unused, climatology is None)
    ]
    aoi = SimpleNamespace(id="aoi-1", config_snapshot={})

    result = await rainfall_service.compute_rainfall_forecast_metrics(db, aoi, horizon_hours=24)

    # 15mm observed lead-in + 10mm forecast tail (None skipped) = full 7-day sum.
    assert result["rainfall_forecast_mm"] == pytest.approx(25.0)
    assert result["forecast_issued_at"] == issued_at
    assert result["horizon_hours"] == 24
    assert result["projected_monthly_anomaly_pct"] is None
    assert result["climatology_available"] is False


async def test_compute_rainfall_forecast_metrics_projects_monthly_anomaly_against_climatology(monkeypatch):
    monkeypatch.setattr(rainfall_service, "aoi_representative_point", lambda aoi: (35.0, 74.0))

    now = datetime.now(timezone.utc)
    climatology = SimpleNamespace(mean_monthly_precip_mm=300.0)
    monkeypatch.setattr(rainfall_service, "ensure_climatology", AsyncMock(return_value=climatology))

    forecast_rows = [SimpleNamespace(valid_at=now + timedelta(minutes=30), precipitation_mm=5.0)]
    observed_rows = [SimpleNamespace(observed_at=now - timedelta(hours=2), precipitation_mm=20.0)]
    # Antecedent lead-in for the rolling window -- doesn't feed the monthly
    # anomaly (that uses month-to-date observed + forecast-within-month below),
    # only rainfall_forecast_mm, which this test doesn't assert on.
    lead_in_rows = [SimpleNamespace(observed_at=now - timedelta(hours=10), precipitation_mm=8.0)]

    db = AsyncMock()
    db.execute.side_effect = [
        _ScalarResult(now - timedelta(hours=1)),  # latest forecast_issued_at
        _RowsResult(lead_in_rows),  # observed antecedent rows (rolling-window lead-in)
        _RowsResult(forecast_rows),  # forecast-tail rows
        _RowsResult(observed_rows),  # month-to-date observed rows
        _RowsResult(forecast_rows),  # forecast-within-month rows (1h horizon stays within the same month)
    ]
    aoi = SimpleNamespace(id="aoi-1", config_snapshot={})

    result = await rainfall_service.compute_rainfall_forecast_metrics(db, aoi, horizon_hours=1)

    # Cross-check against the same real prorating formula, computed
    # independently here with the actual month_to_date + forecast total and
    # the actual elapsed-day fraction (today's elapsed days plus the ~1h of
    # forecast folded in) -- not a hand-picked magic number.
    days_in_month = calendar.monthrange(now.year, now.month)[1]
    elapsed_days_projected = now.day + timedelta(hours=1).total_seconds() / 86400.0
    expected = monthly_anomaly_pct(25.0, 300.0, elapsed_days_projected, days_in_month)

    assert result["climatology_available"] is True
    assert result["projected_monthly_anomaly_pct"] == pytest.approx(expected, rel=1e-4)
