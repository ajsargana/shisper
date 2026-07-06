import numpy as np
import pytest

from app.plugins.change_detection.core import GAINED, LOST, NO_CHANGE, change_summary, diff_masks


def test_diff_masks_detects_gained_and_lost():
    previous = np.array([[True, True, False]])
    current = np.array([[True, False, True]])
    change = diff_masks(previous, current)
    assert change[0, 0] == NO_CHANGE
    assert change[0, 1] == LOST
    assert change[0, 2] == GAINED


def test_diff_masks_raises_on_shape_mismatch():
    with pytest.raises(ValueError):
        diff_masks(np.zeros((2, 2), dtype=bool), np.zeros((3, 3), dtype=bool))


def test_change_summary_computes_areas():
    change = np.array([[GAINED, LOST, NO_CHANGE, NO_CHANGE]])
    summary = change_summary(change, cell_area_m2=100.0)
    assert summary["gained_area_m2"] == 100.0
    assert summary["lost_area_m2"] == 100.0
    assert summary["unchanged_area_m2"] == 200.0
