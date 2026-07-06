"""Cloud masking: primarily Sentinel-2 L2A's Scene Classification Layer (SCL),
falling back to a brightness heuristic if SCL isn't available. Returns a
boolean array where True = obscured/unusable pixel."""

import numpy as np

# Sentinel-2 L2A SCL classes considered unusable for water/snow/vegetation
# analysis: 0=no data, 1=saturated/defective, 3=cloud shadow, 8/9=cloud
# medium/high probability, 10=thin cirrus. (11=snow is kept — it's a real
# surface class, not an obscuration.)
SCL_BAD_VALUES = {0, 1, 3, 8, 9, 10}


def cloud_mask_from_scl(scl: np.ndarray) -> np.ndarray:
    return np.isin(scl, list(SCL_BAD_VALUES))


def cloud_mask_from_brightness(blue_band: np.ndarray, threshold: float = 3000.0) -> np.ndarray:
    """Fallback when SCL isn't available: Sentinel-2 L2A reflectance is scaled
    to ~0-10000; very bright pixels in the blue band are a crude cloud proxy.
    Much less reliable than SCL — only used if the SCL asset is missing."""
    return blue_band.astype(np.float64) > threshold
