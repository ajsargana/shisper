"""NDVI (Rouse et al. 1974): (nir - red) / (nir + red). A supporting layer for
vegetation-loss/land-cover-change monitoring — no dedicated metrics table in
v1, just a raster product other analyses (and future landslide/change work)
can read."""

import numpy as np


def compute_ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    nir = nir.astype(np.float64)
    red = red.astype(np.float64)
    denom = nir + red
    with np.errstate(divide="ignore", invalid="ignore"):
        ndvi = np.where(denom != 0, (nir - red) / denom, 0.0)
    return ndvi
