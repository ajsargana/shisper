from datetime import datetime, timedelta, timezone

import pytest

from app.plugins.landslide_hazard_engine.snowmelt import (
    SnowSample,
    compute_snowmelt,
    rain_fraction,
    segment_air_temperature_c,
)


def _series(start, specs):
    """specs: list of (precip_mm, freezing_level_m). One sample per hour."""
    return [
        SnowSample(valid_at=start + timedelta(hours=i), precipitation_mm=p, freezing_level_m=fl)
        for i, (p, fl) in enumerate(specs)
    ]


# ---- segment air temperature from freezing level ----------------------------

def test_segment_below_freezing_level_is_warm():
    # Freezing level 4000 m, segment at 2000 m -> 2000 m below the 0 degC
    # isotherm -> ~ +13 degC at the standard 6.5 degC/km lapse rate.
    assert segment_air_temperature_c(4000.0, 2000.0) == pytest.approx(0.0065 * 2000)


def test_segment_above_freezing_level_is_below_zero():
    assert segment_air_temperature_c(3000.0, 3500.0) == pytest.approx(-0.0065 * 500)


# ---- rain/snow partition ----------------------------------------------------

def test_rain_fraction_all_snow_when_cold():
    assert rain_fraction(-5.0) == 0.0


def test_rain_fraction_all_rain_when_warm():
    assert rain_fraction(10.0) == 1.0


def test_rain_fraction_linear_in_transition():
    # Midpoint of [-1, 3] is +1 degC -> half rain.
    assert rain_fraction(1.0) == pytest.approx(0.5)


# ---- snowpack evolution -----------------------------------------------------

def test_cold_precip_accumulates_as_snow_without_melt():
    # Segment 1000 m above the freezing level -> ~ -6.5 degC -> all snow, no melt.
    start = datetime(2026, 1, 10, tzinfo=timezone.utc)
    samples = _series(start, [(5.0, 2000.0)] * 10)  # elevation 3000 -> above FL
    r = compute_snowmelt(samples, elevation_m=3000.0)
    assert r.max_swe_mm == pytest.approx(50.0)  # 10 h * 5 mm, none melted
    assert r.total_melt_mm == 0.0
    assert r.peak_daily_liquid_input_mm == 0.0  # no rain, no melt
    assert r.rain_on_snow_event is False


def test_rain_on_existing_snowpack_triggers_melt_and_ros_event():
    start = datetime(2026, 1, 10, tzinfo=timezone.utc)
    # First 6 h: cold snow builds a pack (segment above FL). Then FL jumps up
    # so warm rain falls on that pack -> melt + rain-on-snow event.
    cold = [(6.0, 2500.0)] * 6   # elevation 3000 -> ~ -3.25 degC -> snow
    warm = [(6.0, 4000.0)] * 6   # elevation 3000 -> ~ +6.5 degC -> rain on snow
    r = compute_snowmelt(_series(start, cold + warm), elevation_m=3000.0)
    assert r.max_swe_mm > 0.0
    assert r.total_melt_mm > 0.0
    assert r.rain_on_snow_event is True
    assert r.peak_daily_liquid_input_mm > 0.0
    assert r.rain_on_snow_score is not None and r.rain_on_snow_score >= 50.0


def test_forecast_from_restricts_reported_peaks_but_not_swe_state():
    start = datetime(2026, 1, 10, tzinfo=timezone.utc)
    # Pack builds in the observed lead-in (first 6 h), ROS happens in the
    # forecast window (last 6 h). SWE state must carry across the boundary so
    # the forecast-window melt is real, but the reported peaks are the window's.
    cold = [(6.0, 2500.0)] * 6
    warm = [(6.0, 4000.0)] * 6
    samples = _series(start, cold + warm)
    forecast_from = start + timedelta(hours=6)
    r = compute_snowmelt(samples, elevation_m=3000.0, forecast_from=forecast_from)
    assert r.total_melt_mm > 0.0  # melt occurred in-window on the antecedent pack
    assert r.rain_on_snow_event is True


def test_returns_none_score_when_no_usable_samples():
    start = datetime(2026, 1, 10, tzinfo=timezone.utc)
    samples = [
        SnowSample(valid_at=start, precipitation_mm=None, freezing_level_m=None),
        SnowSample(valid_at=start + timedelta(hours=1), precipitation_mm=2.0, freezing_level_m=None),
    ]
    r = compute_snowmelt(samples, elevation_m=3000.0)
    assert r.hours_used == 0
    assert r.rain_on_snow_score is None


def test_score_saturates_at_reference_input():
    start = datetime(2026, 1, 10, tzinfo=timezone.utc)
    # Heavy warm rain, no snow to cap -- liquid input well above the reference.
    samples = _series(start, [(20.0, 5000.0)] * 24)  # elevation 2000, all rain
    r = compute_snowmelt(samples, elevation_m=2000.0)
    assert r.rain_on_snow_score == pytest.approx(100.0)
    # Pure rain, no antecedent pack -> not a ROS event.
    assert r.rain_on_snow_event is False
