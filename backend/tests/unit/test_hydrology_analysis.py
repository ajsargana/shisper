import numpy as np
import pytest

from app.plugins.hydrology_analysis.core import (
    LATENT_HEAT_FUSION_WATER_J_KG,
    active_layer_thaw_depth_m,
    drainage_density_km_km2,
    flash_flood_susceptibility_index,
    hydrologic_soil_group,
    runoff_curve_number,
    runoff_potential_category,
    thermal_conductivity_w_mk,
    toe_erosion_proxy,
)


def test_hydrologic_soil_group_buckets_by_clay_pct():
    assert hydrologic_soil_group(5.0) == "A"
    assert hydrologic_soil_group(18.0) == "B"
    assert hydrologic_soil_group(30.0) == "C"
    assert hydrologic_soil_group(50.0) == "D"


def test_runoff_curve_number_known_tr55_values():
    # Woods, group A -> 30 (real TR-55 table value)
    assert runoff_curve_number(10, "A") == 30
    # Urban (built-up), group D -> 95
    assert runoff_curve_number(50, "D") == 95
    # Water -> 100 regardless of group
    assert runoff_curve_number(80, "B") == 100


def test_runoff_curve_number_raises_on_unrecognized_class():
    with pytest.raises(ValueError):
        runoff_curve_number(999, "A")


def test_runoff_potential_category_buckets():
    assert runoff_potential_category(50) == "low"
    assert runoff_potential_category(65) == "moderate"
    assert runoff_potential_category(80) == "high"
    assert runoff_potential_category(90) == "very_high"


def test_drainage_density_zero_for_empty_stream_mask():
    mask = np.zeros((10, 10), dtype=bool)
    assert drainage_density_km_km2(mask, cell_size_m=30.0, area_m2=1_000_000) == 0.0


def test_drainage_density_computes_real_ratio():
    mask = np.zeros((10, 10), dtype=bool)
    mask[5, :] = True  # 10 cells x 30m = 300m of stream
    area_m2 = 1_000_000  # 1 km^2
    density = drainage_density_km_km2(mask, cell_size_m=30.0, area_m2=area_m2)
    assert density == pytest.approx(0.3 / 1.0)  # 0.3km stream / 1km^2 area


def test_toe_erosion_proxy_higher_for_steep_and_close():
    close_steep = toe_erosion_proxy(distance_to_river_m=50, mean_slope_deg=45)
    far_flat = toe_erosion_proxy(distance_to_river_m=5000, mean_slope_deg=5)
    assert close_steep > far_flat


def test_toe_erosion_proxy_bounded_0_1():
    value = toe_erosion_proxy(distance_to_river_m=0, mean_slope_deg=90)
    assert 0.0 <= value <= 1.0


def test_flash_flood_index_all_factors_available():
    score, confidence = flash_flood_susceptibility_index(
        rainfall_7d_mm=150.0, drainage_density=5.0, mean_slope_deg=45.0, curve_number=95
    )
    assert confidence == pytest.approx(100.0)
    assert score == pytest.approx(100.0)


def test_flash_flood_index_rescales_over_available_factors_only():
    score_all, conf_all = flash_flood_susceptibility_index(100.0, 2.0, 20.0, 70)
    score_partial, conf_partial = flash_flood_susceptibility_index(100.0, None, None, None)
    assert conf_partial < conf_all
    assert conf_partial == pytest.approx(30.0)  # only rainfall's weight (0.30) available


def test_flash_flood_index_zero_confidence_when_nothing_available():
    score, confidence = flash_flood_susceptibility_index(None, None, None, None)
    assert score == 0.0
    assert confidence == 0.0


# ---- thermal_conductivity_w_mk ------------------------------------------

def test_thermal_conductivity_pure_end_members():
    assert thermal_conductivity_w_mk(clay_pct=0, sand_pct=100, silt_pct=0) == pytest.approx(2.0)
    assert thermal_conductivity_w_mk(clay_pct=100, sand_pct=0, silt_pct=0) == pytest.approx(1.4)
    assert thermal_conductivity_w_mk(clay_pct=0, sand_pct=0, silt_pct=100) == pytest.approx(1.6)


def test_thermal_conductivity_uses_geometric_not_arithmetic_mean():
    # Regression test for a real review finding: an arithmetic blend always
    # overstates conductivity relative to the geometric one (AM >= GM), and
    # soil-physics literature (Johansen 1975, Farouki 1981) supports the
    # geometric convention -- this pins the behavior so a future refactor
    # can't silently regress back to a naive weighted average.
    clay_pct, sand_pct, silt_pct = 30.0, 40.0, 30.0
    k_geometric = thermal_conductivity_w_mk(clay_pct, sand_pct, silt_pct)
    k_arithmetic = (0.4 * 2.0) + (0.3 * 1.4) + (0.3 * 1.6)
    assert k_geometric < k_arithmetic


def test_thermal_conductivity_normalizes_fractions_not_summing_to_100():
    # SoilGrids also reports organic carbon, so clay+sand+silt often sum a
    # little under 100 -- must still normalize to fractions summing to 1.
    scaled = thermal_conductivity_w_mk(clay_pct=27.0, sand_pct=36.0, silt_pct=27.0)  # sums to 90
    unscaled = thermal_conductivity_w_mk(clay_pct=30.0, sand_pct=40.0, silt_pct=30.0)  # sums to 100, same ratios
    assert scaled == pytest.approx(unscaled)


def test_thermal_conductivity_raises_on_zero_total():
    with pytest.raises(ValueError):
        thermal_conductivity_w_mk(clay_pct=0, sand_pct=0, silt_pct=0)


# ---- active_layer_thaw_depth_m ------------------------------------------

def test_active_layer_thaw_depth_plausible_magnitude_for_realistic_inputs():
    # Hand-computed: k_t~=1.68 (30/40/30 texture), I=500 degree-days,
    # rho_dry=1400 kg/m3, w=0.2 -> z ~= 1.246m. This is the tripwire for the
    # real ×86400 units bug caught in review: omitting that conversion
    # would silently produce ~5mm instead of ~1.25m.
    k_t = thermal_conductivity_w_mk(clay_pct=30, sand_pct=40, silt_pct=30)
    z = active_layer_thaw_depth_m(
        thawing_index_degree_days=500.0, thermal_conductivity_w_mk=k_t,
        dry_bulk_density_kg_m3=1400.0, volumetric_water_content=0.2,
    )
    assert z == pytest.approx(1.246, abs=0.01)
    assert 0.1 <= z <= 3.0


def test_active_layer_thaw_depth_scales_with_sqrt_seconds_per_day():
    # Directly pins the degree-days -> degree-seconds conversion: the
    # correct depth must be sqrt(86400) (~293.9x) larger than what a caller
    # would get by passing the raw degree-day sum straight into a formula
    # with no day->second conversion at all.
    z_correct = active_layer_thaw_depth_m(
        thawing_index_degree_days=500.0, thermal_conductivity_w_mk=1.68,
        dry_bulk_density_kg_m3=1400.0, volumetric_water_content=0.2,
    )
    naive_wrong = np.sqrt(2.0 * 1.68 * 500.0 / (LATENT_HEAT_FUSION_WATER_J_KG * 1400.0 * 0.2))
    assert z_correct == pytest.approx(naive_wrong * np.sqrt(86400.0))


def test_active_layer_thaw_depth_raises_on_non_positive_inputs():
    with pytest.raises(ValueError):
        active_layer_thaw_depth_m(0.0, 1.68, 1400.0, 0.2)
    with pytest.raises(ValueError):
        active_layer_thaw_depth_m(500.0, 0.0, 1400.0, 0.2)
    with pytest.raises(ValueError):
        active_layer_thaw_depth_m(500.0, 1.68, 1400.0, 0.0)
