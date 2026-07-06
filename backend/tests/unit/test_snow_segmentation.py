import numpy as np

from app.plugins.snow_segmentation.core import compute_ndsi, snow_mask


def test_compute_ndsi_positive_over_snow():
    # Snow: high green (bright, visible), low SWIR (absorbed). Bare rock: opposite.
    green = np.array([[9000, 1000]], dtype=np.float64)
    swir16 = np.array([[1000, 9000]], dtype=np.float64)
    ndsi = compute_ndsi(green, swir16)
    assert ndsi[0, 0] > 0.4
    assert ndsi[0, 1] < 0


def test_snow_mask_applies_threshold_and_valid_mask():
    ndsi = np.array([[0.5, 0.5, 0.1]])
    valid_mask = np.array([[True, False, True]])
    mask = snow_mask(ndsi, valid_mask)
    assert mask[0, 0]
    assert not mask[0, 1]  # cloud-obscured, excluded regardless of NDSI
    assert not mask[0, 2]  # below threshold
