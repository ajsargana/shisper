import numpy as np
import pytest

from app.ingestion.forest_loss import (
    baseline_tree_cover_pct,
    cumulative_loss_pct_within_lookback,
    tiles_covering_bbox,
)


def test_baseline_tree_cover_pct_is_mean_of_pixels():
    pixels = np.array([0, 50, 100, 100])
    assert baseline_tree_cover_pct(pixels) == 62.5


def test_baseline_tree_cover_pct_raises_on_empty_window():
    with pytest.raises(ValueError):
        baseline_tree_cover_pct(np.array([]))


def test_cumulative_loss_excludes_zero_no_loss_pixels():
    # 0 = no loss (not a valid "loss in baseline year" value) -- must be excluded.
    pixels = np.array([0, 0, 0, 0])
    assert cumulative_loss_pct_within_lookback(pixels, lookback_years=10, reference_year=2026) == 0.0


def test_cumulative_loss_counts_only_within_lookback_window():
    # lossyear values are years-since-2000: 20 -> 2020, 5 -> 2005.
    # reference_year=2026, lookback_years=10 -> window is [2016, 2026].
    pixels = np.array([20, 20, 5, 5])  # 2 pixels in-window (2020), 2 out (2005)
    result = cumulative_loss_pct_within_lookback(pixels, lookback_years=10, reference_year=2026)
    assert result == 50.0


def test_cumulative_loss_raises_on_empty_window():
    with pytest.raises(ValueError):
        cumulative_loss_pct_within_lookback(np.array([]), lookback_years=10, reference_year=2026)


def test_tiles_covering_bbox_single_tile():
    # A small bbox fully inside one 10-degree cell -> exactly one tile label.
    tiles = tiles_covering_bbox(72.5, 34.5, 73.0, 35.0)
    assert tiles == ["40N_070E"]


def test_tiles_covering_bbox_spans_multiple_tiles():
    # bbox straddling both the 60/70 E and 20/30 N ten-degree boundaries.
    tiles = tiles_covering_bbox(69.5, 29.5, 70.5, 30.5)
    assert set(tiles) == {"30N_060E", "30N_070E", "40N_060E", "40N_070E"}


def test_tile_label_handles_southern_and_western_hemispheres():
    tiles = tiles_covering_bbox(-75.5, -15.5, -75.0, -15.0)
    assert tiles == ["10S_080W"]
