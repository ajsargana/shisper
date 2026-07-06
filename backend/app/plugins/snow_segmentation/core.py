"""NDSI (Normalized Difference Snow Index; Dozier 1989, Hall et al. 1995):
(green - swir1) / (green + swir1). NDSI > 0.4 is the standard literature
threshold for "snow" over land pixels."""

import numpy as np

NDSI_SNOW_THRESHOLD = 0.4


def compute_ndsi(green: np.ndarray, swir16: np.ndarray) -> np.ndarray:
    green = green.astype(np.float64)
    swir16 = swir16.astype(np.float64)
    denom = green + swir16
    with np.errstate(divide="ignore", invalid="ignore"):
        ndsi = np.where(denom != 0, (green - swir16) / denom, 0.0)
    return ndsi


def snow_mask(ndsi: np.ndarray, valid_mask: np.ndarray, threshold: float = NDSI_SNOW_THRESHOLD) -> np.ndarray:
    return (ndsi > threshold) & valid_mask
