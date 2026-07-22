import numpy as np
import pytest

from app.plugins.vegetation_change_detection.core import (
    GAIN,
    LOSS,
    NO_CHANGE,
    change_summary,
    classify_change,
    ndvi_difference,
)


def test_ndvi_difference_computes_signed_delta():
    previous = np.array([[0.5, 0.2, 0.8]])
    current = np.array([[0.3, 0.2, 0.9]])
    diff = ndvi_difference(previous, current)
    assert np.allclose(diff, [-0.2, 0.0, 0.1])


def test_ndvi_difference_raises_on_shape_mismatch():
    with pytest.raises(ValueError):
        ndvi_difference(np.zeros((2, 2)), np.zeros((3, 3)))


def test_classify_change_uses_threshold_not_any_nonzero_diff():
    diff = np.array([-0.3, -0.05, 0.0, 0.05, 0.3])
    change = classify_change(diff, threshold=0.15)
    assert list(change) == [LOSS, NO_CHANGE, NO_CHANGE, NO_CHANGE, GAIN]


def test_change_summary_computes_areas_and_mean():
    diff = np.array([[-0.3, 0.3, 0.0, -0.3]])
    change = classify_change(diff, threshold=0.15)
    summary = change_summary(diff, change, cell_area_m2=100.0)
    assert summary["vegetation_loss_area_m2"] == 200.0
    assert summary["vegetation_gain_area_m2"] == 100.0
    assert summary["mean_ndvi_change"] == pytest.approx(-0.075)
