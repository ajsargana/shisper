import numpy as np

from app.plugins.vegetation_index.core import compute_ndvi


def test_compute_ndvi_positive_over_vegetation():
    # Vegetation: high NIR (reflected), low red (absorbed by chlorophyll).
    nir = np.array([[8000, 1000]], dtype=np.float64)
    red = np.array([[1000, 8000]], dtype=np.float64)
    ndvi = compute_ndvi(nir, red)
    assert ndvi[0, 0] > 0
    assert ndvi[0, 1] < 0


def test_compute_ndvi_handles_zero_denominator():
    assert compute_ndvi(np.array([[0.0]]), np.array([[0.0]]))[0, 0] == 0.0
