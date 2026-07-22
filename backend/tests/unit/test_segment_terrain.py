import numpy as np

from app.plugins.segment_terrain_analysis.core import (
    curvature,
    relative_relief_m,
    terrain_position_index,
    terrain_roughness_index,
    topographic_wetness_index,
)


def test_curvature_is_zero_on_a_flat_plane():
    dem = np.full((20, 20), 100.0)
    profile, plan = curvature(dem, cell_size_m=10.0)
    assert np.allclose(profile, 0.0)
    assert np.allclose(plan, 0.0)


def test_profile_curvature_matches_analytic_value_on_a_parabolic_valley():
    # dem = 0.5 * a * x^2 is an exact parabola in x (constant in y) -- for a
    # pure quadratic, central finite differences are algebraically exact, so
    # profile curvature should equal exactly -2a away from the x=0 apex
    # (the formula is singular where fx=fy=0, so we check off-apex cells).
    cell_size_m = 10.0
    a = 0.002
    cols = np.arange(30) * cell_size_m
    x = cols - cols.mean()  # centered so the valley's apex sits mid-grid
    row = 0.5 * a * x**2
    dem = np.tile(row, (30, 1))

    profile, _plan = curvature(dem, cell_size_m)
    # A valley (upward-curving parabola, a>0) is concave -> negative profile
    # curvature, by this module's sign convention.
    interior_off_apex = profile[10:-10, 5:12]  # away from edges and the x=0 apex
    assert np.allclose(interior_off_apex, -2 * a, atol=1e-6)


def test_profile_curvature_is_positive_on_a_convex_ridge():
    # dem = -0.5 * a * x^2 is a ridge (convex, highest at the apex).
    cell_size_m = 10.0
    a = 0.002
    cols = np.arange(30) * cell_size_m
    x = cols - cols.mean()
    row = -0.5 * a * x**2
    dem = np.tile(row, (30, 1))

    profile, _plan = curvature(dem, cell_size_m)
    interior_off_apex = profile[10:-10, 5:12]
    assert np.allclose(interior_off_apex, 2 * a, atol=1e-6)


def test_terrain_roughness_index_is_zero_on_a_flat_plane():
    dem = np.full((10, 10), 50.0)
    tri = terrain_roughness_index(dem)
    assert np.allclose(tri, 0.0)


def test_terrain_roughness_index_increases_with_local_elevation_jump():
    flat = np.full((10, 10), 50.0)
    bumpy = flat.copy()
    bumpy[5, 5] = 80.0  # one sharp local spike
    tri_flat = terrain_roughness_index(flat)
    tri_bumpy = terrain_roughness_index(bumpy)
    assert tri_flat[5, 5] == 0.0
    assert tri_bumpy[5, 5] > 0.0
    # the spike's 8 immediate neighbors should also register nonzero roughness
    assert tri_bumpy[4, 5] > 0.0


def test_terrain_position_index_positive_on_a_local_peak_negative_in_a_pit():
    dem = np.full((21, 21), 100.0)
    dem[10, 10] = 150.0  # a peak surrounded by flat terrain
    tpi_peak = terrain_position_index(dem, window_px=5)
    assert tpi_peak[10, 10] > 0

    dem_pit = np.full((21, 21), 100.0)
    dem_pit[10, 10] = 50.0  # a pit surrounded by flat terrain
    tpi_pit = terrain_position_index(dem_pit, window_px=5)
    assert tpi_pit[10, 10] < 0


def test_relative_relief_is_max_minus_min():
    dem = np.array([[10.0, 20.0], [5.0, 45.0]])
    assert relative_relief_m(dem) == 40.0


def test_relative_relief_ignores_nan():
    dem = np.array([[10.0, np.nan], [5.0, 45.0]])
    assert relative_relief_m(dem) == 40.0


def test_relative_relief_zero_for_all_nan():
    dem = np.full((3, 3), np.nan)
    assert relative_relief_m(dem) == 0.0


def test_twi_increases_with_flow_accumulation():
    flow_accum = np.array([[1.0, 1000.0]])
    slope = np.array([[10.0, 10.0]])
    twi = topographic_wetness_index(flow_accum, slope, cell_size_m=30.0)
    assert twi[0, 1] > twi[0, 0]


def test_twi_decreases_with_steeper_slope():
    flow_accum = np.array([[100.0, 100.0]])
    slope = np.array([[5.0, 45.0]])
    twi = topographic_wetness_index(flow_accum, slope, cell_size_m=30.0)
    assert twi[0, 0] > twi[0, 1]


def test_twi_finite_on_flat_terrain():
    # slope=0 would divide by tan(0)=0 without the epsilon floor -- must stay
    # finite (a large but real number), not +inf.
    flow_accum = np.array([[1.0]])
    slope = np.array([[0.0]])
    twi = topographic_wetness_index(flow_accum, slope, cell_size_m=30.0)
    assert np.isfinite(twi).all()


def test_twi_finite_with_realistic_multi_cell_array():
    rng = np.random.default_rng(0)
    flow_accum = rng.uniform(1, 5000, size=(10, 10))
    slope = rng.uniform(0, 60, size=(10, 10))
    twi = topographic_wetness_index(flow_accum, slope, cell_size_m=30.0)
    assert np.isfinite(twi).all()
