"""Bare Soil Index (Rikimaru et al. 2002): ((swir + red) - (nir + blue)) /
((swir + red) + (nir + blue)). Same ratio-difference form as
compute_ndvi/compute_ndwi/compute_ndsi elsewhere in this codebase. Higher
values indicate more exposed soil/rock (vegetation loss, slope failure
scars) -- a real landslide-susceptibility input, distinct from
vegetation_index's NDVI (which measures the opposite: photosynthetic
vegetation cover)."""

import numpy as np


def compute_bsi(swir: np.ndarray, red: np.ndarray, nir: np.ndarray, blue: np.ndarray) -> np.ndarray:
    swir = swir.astype(np.float64)
    red = red.astype(np.float64)
    nir = nir.astype(np.float64)
    blue = blue.astype(np.float64)
    numerator = (swir + red) - (nir + blue)
    denominator = (swir + red) + (nir + blue)
    with np.errstate(divide="ignore", invalid="ignore"):
        bsi = np.where(denominator != 0, numerator / denominator, 0.0)
    return bsi
