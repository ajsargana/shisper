import numpy as np
import pytest
from rasterio.transform import Affine

from app.ingestion.hma_dem import tif_url_from_umm
from app.plugins.glof_risk_engine.core import FactorInput, compute_risk_score, normalize
from app.plugins.susceptibility_mapping.core import (
    merge_fill,
    normalize_array,
    pixel_susceptibility,
    refine_grid,
    susceptibility_stats,
)
from app.plugins.susceptibility_mapping.service import segment_in_configured_range

THRESHOLDS = {
    "slope": {"low": 0, "high": 45},
    "twi": {"low": 3, "high": 12},
    "curvature": {"low": 0.01, "high": -0.01},  # inverted
    "rainfall_7d": {"low": 0, "high": 200},
}
WEIGHTS = {"slope": 0.15, "twi": 0.05, "curvature": 0.05, "rainfall_7d": 0.12}


def test_normalize_array_matches_scalar_normalize():
    values = np.array([-10.0, 0.0, 22.5, 45.0, 90.0])
    result = normalize_array(values, 0, 45)
    for raw, got in zip(values, result):
        assert got == pytest.approx(normalize(float(raw), 0, 45))


def test_normalize_array_inverted_thresholds():
    # curvature: low=0.01 (safe, convex), high=-0.01 (risky, concave)
    result = normalize_array(np.array([0.01, 0.0, -0.01]), 0.01, -0.01)
    assert result == pytest.approx([0.0, 0.5, 1.0])


def test_normalize_array_equal_thresholds_returns_zero():
    assert normalize_array(np.array([5.0]), 3, 3) == pytest.approx([0.0])


def test_normalize_array_propagates_nan():
    result = normalize_array(np.array([np.nan, 22.5]), 0, 45)
    assert np.isnan(result[0])
    assert result[1] == pytest.approx(0.5)


def test_pixel_susceptibility_mean_reproduces_segment_score():
    """The design invariant: replacing each raster with its own mean must
    reproduce the segment engine's score exactly -- the raster is a spatial
    decomposition of the same number, not a second model."""
    slope = np.array([[10.0, 20.0], [30.0, 40.0]])
    twi = np.array([[4.0, 6.0], [8.0, 10.0]])
    constant = [
        FactorInput(name="rainfall_7d", available=True, raw_value=50.0, weight=0.12,
                    data_source="computed", low=0, high=200),
        FactorInput(name="curvature", available=False, raw_value=None, weight=0.05,
                    data_source="computed", low=0.01, high=-0.01),
    ]

    score = pixel_susceptibility({"slope": slope, "twi": twi}, constant, THRESHOLDS, WEIGHTS)

    segment_factors = [
        FactorInput(name="slope", available=True, raw_value=float(np.mean(slope)), weight=0.15,
                    data_source="computed", low=0, high=45),
        FactorInput(name="twi", available=True, raw_value=float(np.mean(twi)), weight=0.05,
                    data_source="computed", low=3, high=12),
        *constant,
    ]
    segment = compute_risk_score(segment_factors, {"low": 0, "moderate": 25, "elevated": 50})

    # Mean of the pixel scores == the segment engine's score on mean inputs.
    # (Linear normalization + no pixel hits the clip bounds in this setup.)
    assert float(np.mean(score)) == pytest.approx(segment.overall_score)


def test_pixel_susceptibility_unavailable_factor_counts_toward_weight_but_not_score():
    slope = np.array([[45.0]])  # normalized 1.0
    available_only = pixel_susceptibility({"slope": slope}, [], THRESHOLDS, WEIGHTS)
    with_unavailable = pixel_susceptibility(
        {"slope": slope},
        [FactorInput(name="curvature", available=False, raw_value=None, weight=0.05,
                     data_source="computed", low=0.01, high=-0.01)],
        THRESHOLDS, WEIGHTS,
    )
    # Unavailable factors are excluded from the denominator too (same as
    # compute_risk_score) -- both cases score over available weight only.
    assert available_only[0, 0] == pytest.approx(100.0)
    assert with_unavailable[0, 0] == pytest.approx(100.0)


def test_pixel_susceptibility_nan_pixel_drops_that_factor_locally():
    slope = np.array([[45.0, np.nan]])
    twi = np.array([[12.0, 12.0]])
    score = pixel_susceptibility({"slope": slope, "twi": twi}, [], THRESHOLDS, WEIGHTS)
    assert score[0, 0] == pytest.approx(100.0)
    # Right pixel: slope unavailable there, twi fully risky -> still 100 over
    # the remaining available weight, not diluted by the missing factor.
    assert score[0, 1] == pytest.approx(100.0)


def test_pixel_susceptibility_all_nan_pixel_is_nan():
    slope = np.array([[np.nan]])
    score = pixel_susceptibility({"slope": slope}, [], THRESHOLDS, WEIGHTS)
    assert np.isnan(score[0, 0])


def test_pixel_susceptibility_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape"):
        pixel_susceptibility(
            {"slope": np.zeros((2, 2)), "twi": np.zeros((3, 3))}, [], THRESHOLDS, WEIGHTS
        )


def test_susceptibility_stats_hotspot_location_and_percentiles():
    score = np.array([
        [10.0, 20.0, np.nan],
        [30.0, 95.0, 40.0],
    ])
    stats = susceptibility_stats(score, elevated_cutoff=50.0)
    assert stats is not None
    assert stats.max_score == pytest.approx(95.0)
    assert stats.max_pixel_rowcol == (1, 1)
    assert stats.valid_pixel_count == 5
    assert stats.mean_score == pytest.approx(39.0)
    assert stats.pct_pixels_at_or_above_elevated == pytest.approx(20.0)  # 1 of 5


def test_susceptibility_stats_all_nan_returns_none():
    assert susceptibility_stats(np.full((2, 2), np.nan), elevated_cutoff=50.0) is None


def _snapshot(segment_index, cfg):
    return {"segment_index": segment_index, "susceptibility_mapping": cfg}


def test_segment_range_disabled_or_missing_config_processes_nothing():
    assert segment_in_configured_range(_snapshot(60, {})) is False
    assert segment_in_configured_range(_snapshot(60, {"enabled": False})) is False
    assert segment_in_configured_range({"segment_index": 60}) is False
    # legacy snapshot where the key is absent entirely (pre-reload corridors)
    assert segment_in_configured_range({"segment_index": 60, "susceptibility_mapping": None}) is False


def test_segment_range_bounds_are_inclusive():
    cfg = {"enabled": True, "segment_index_start": 55, "segment_index_end": 104}
    assert segment_in_configured_range(_snapshot(54, cfg)) is False
    assert segment_in_configured_range(_snapshot(55, cfg)) is True
    assert segment_in_configured_range(_snapshot(104, cfg)) is True
    assert segment_in_configured_range(_snapshot(105, cfg)) is False


def test_segment_range_open_end_defaults():
    assert segment_in_configured_range(_snapshot(1, {"enabled": True})) is True
    assert segment_in_configured_range(_snapshot(999, {"enabled": True})) is True
    assert segment_in_configured_range(
        _snapshot(10, {"enabled": True, "segment_index_start": 11})
    ) is False


def test_non_segment_aoi_never_in_range():
    # a lake AOI has no segment_index at all
    assert segment_in_configured_range({"susceptibility_mapping": {"enabled": True}}) is False


def test_refine_grid_preserves_extent_and_origin():
    # 10 x 8 pixels at 30m -> same 300m x 240m extent at ~8m cells
    transform = Affine(30.0, 0.0, 500_000.0, 0.0, -30.0, 3_900_000.0)
    fine_transform, (height, width) = refine_grid(transform, (8, 10), 8.0)
    assert (fine_transform.c, fine_transform.f) == (500_000.0, 3_900_000.0)
    assert width * fine_transform.a == pytest.approx(10 * 30.0)
    assert height * (-fine_transform.e) == pytest.approx(8 * 30.0)
    # cell size lands as close to 8m as the fixed extent allows
    assert fine_transform.a == pytest.approx(8.0, abs=0.35)
    assert fine_transform.b == 0 and fine_transform.d == 0


def test_refine_grid_rejects_rotated_transform():
    rotated = Affine(30.0, 1.0, 0.0, 1.0, -30.0, 0.0)
    with pytest.raises(ValueError, match="axis-aligned"):
        refine_grid(rotated, (4, 4), 8.0)


def test_merge_fill_prefers_primary_and_reports_fraction():
    primary = np.array([[1.0, np.nan], [np.nan, 4.0]])
    fallback = np.array([[9.0, 2.0], [np.nan, 9.0]])
    merged, fraction = merge_fill(primary, fallback)
    assert merged[0, 0] == 1.0  # primary wins where finite
    assert merged[0, 1] == 2.0  # fallback fills the void
    assert np.isnan(merged[1, 0])  # void in both stays void, never fabricated
    assert merged[1, 1] == 4.0
    assert fraction == pytest.approx(2 / 3)  # 2 primary of 3 finite output cells


def test_merge_fill_all_nan_returns_zero_fraction():
    merged, fraction = merge_fill(np.full((2, 2), np.nan), np.full((2, 2), np.nan))
    assert np.isnan(merged).all()
    assert fraction == 0.0


def test_merge_fill_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape"):
        merge_fill(np.zeros((2, 2)), np.zeros((3, 3)))


def test_hma_tif_url_extraction():
    entry = {
        "umm": {
            "RelatedUrls": [
                {"URL": "s3://bucket/HMA_DEM8m_MOS_tile-368.tif"},
                {"URL": "https://data.nsidc.earthdatacloud.nasa.gov/x/HMA_DEM8m_MOS_tile-368.tif.xml"},
                {"URL": "https://data.nsidc.earthdatacloud.nasa.gov/x/HMA_DEM8m_MOS_tile-368.tif"},
            ]
        }
    }
    assert tif_url_from_umm(entry).endswith("tile-368.tif")
    assert tif_url_from_umm({"umm": {"RelatedUrls": []}}) is None
