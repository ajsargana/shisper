from app.plugins.lake_metrics.core import estimate_volume_m3, pct_change


def test_estimate_volume_increases_with_area():
    small = estimate_volume_m3(10_000)
    large = estimate_volume_m3(100_000)
    assert 0 < small < large


def test_estimate_volume_matches_known_coefficients():
    # V = 0.104 * A^1.42, sanity-check against a hand-computed value.
    area = 500_000.0
    expected = 0.104 * area**1.42
    assert estimate_volume_m3(area) == expected


def test_pct_change_basic():
    assert pct_change(110, 100) == 10.0
    assert pct_change(90, 100) == -10.0


def test_pct_change_none_when_no_previous_value():
    assert pct_change(100, None) is None
    assert pct_change(100, 0) is None
