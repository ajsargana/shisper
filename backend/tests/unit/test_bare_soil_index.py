import numpy as np

from app.plugins.bare_soil_index.core import compute_bsi


def test_compute_bsi_positive_over_bare_soil_rock():
    # Bare soil/rock: high SWIR+red reflectance, low NIR (no vegetation),
    # moderate blue -> positive BSI.
    swir = np.array([[6000.0]])
    red = np.array([[4000.0]])
    nir = np.array([[1500.0]])
    blue = np.array([[2000.0]])
    bsi = compute_bsi(swir, red, nir, blue)
    assert bsi[0, 0] > 0


def test_compute_bsi_negative_over_dense_vegetation():
    # Dense vegetation: high NIR (leaf structure), low SWIR+red -> negative BSI.
    swir = np.array([[1500.0]])
    red = np.array([[1000.0]])
    nir = np.array([[6000.0]])
    blue = np.array([[800.0]])
    bsi = compute_bsi(swir, red, nir, blue)
    assert bsi[0, 0] < 0


def test_compute_bsi_handles_zero_denominator():
    swir = np.array([[0.0]])
    red = np.array([[0.0]])
    nir = np.array([[0.0]])
    blue = np.array([[0.0]])
    bsi = compute_bsi(swir, red, nir, blue)
    assert bsi[0, 0] == 0.0
