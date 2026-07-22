import pytest

from app.plugins.hydrology_analysis.soil_moisture_proxy import (
    MAX_VOLUMETRIC_WATER_CONTENT,
    MIN_VOLUMETRIC_WATER_CONTENT,
    apply_fitted_proxy,
    fit_proxy_to_smap,
    soil_moisture_proxy_index,
)


def test_proxy_index_higher_for_wetter_conditions():
    wet = soil_moisture_proxy_index(rainfall_7d_mm=180.0, monthly_rainfall_anomaly_pct=80.0, twi=11.0, mean_temp_c=0.0)
    dry = soil_moisture_proxy_index(rainfall_7d_mm=5.0, monthly_rainfall_anomaly_pct=-25.0, twi=3.5, mean_temp_c=28.0)
    assert wet > dry


def test_proxy_index_bounded_0_1():
    value = soil_moisture_proxy_index(rainfall_7d_mm=1000.0, monthly_rainfall_anomaly_pct=500.0, twi=50.0, mean_temp_c=-50.0)
    assert 0.0 <= value <= 1.0
    value2 = soil_moisture_proxy_index(rainfall_7d_mm=-100.0, monthly_rainfall_anomaly_pct=-500.0, twi=-5.0, mean_temp_c=100.0)
    assert 0.0 <= value2 <= 1.0


def test_proxy_index_rescales_when_twi_unavailable():
    # backtest.py's real-event path never computes TWI at all -- the proxy
    # must still return a real value from the other 3 factors, not None or
    # a silently-zero-filled TWI contribution.
    with_twi = soil_moisture_proxy_index(rainfall_7d_mm=100.0, monthly_rainfall_anomaly_pct=20.0, twi=7.0, mean_temp_c=10.0)
    without_twi = soil_moisture_proxy_index(rainfall_7d_mm=100.0, monthly_rainfall_anomaly_pct=20.0, twi=None, mean_temp_c=10.0)
    assert without_twi is not None
    assert 0.0 <= without_twi <= 1.0


def test_proxy_index_none_when_nothing_available():
    assert soil_moisture_proxy_index(None, None, None, None) is None


def test_fit_proxy_to_smap_recovers_known_linear_relationship():
    # real_smap = 0.1 + 0.3*proxy, exactly, across 5 points -- fit should
    # recover slope/intercept close to those exactly.
    paired = [(x, 0.1 + 0.3 * x) for x in (0.0, 0.25, 0.5, 0.75, 1.0)]
    slope, intercept = fit_proxy_to_smap(paired)
    assert slope == pytest.approx(0.3, abs=1e-6)
    assert intercept == pytest.approx(0.1, abs=1e-6)


def test_fit_proxy_to_smap_raises_with_fewer_than_two_points():
    with pytest.raises(ValueError):
        fit_proxy_to_smap([(0.5, 0.2)])
    with pytest.raises(ValueError):
        fit_proxy_to_smap([])


def test_fit_proxy_to_smap_raises_when_proxy_has_no_variance():
    with pytest.raises(ValueError):
        fit_proxy_to_smap([(0.5, 0.1), (0.5, 0.2), (0.5, 0.3)])


def test_apply_fitted_proxy_clamps_to_physical_range():
    assert apply_fitted_proxy(proxy_index=0.0, slope=10.0, intercept=100.0) == MAX_VOLUMETRIC_WATER_CONTENT
    assert apply_fitted_proxy(proxy_index=0.0, slope=10.0, intercept=-100.0) == MIN_VOLUMETRIC_WATER_CONTENT


def test_apply_fitted_proxy_normal_range():
    value = apply_fitted_proxy(proxy_index=0.5, slope=0.3, intercept=0.1)
    assert value == pytest.approx(0.25)
