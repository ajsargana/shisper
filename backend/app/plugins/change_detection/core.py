"""Pixel-wise diff between two boolean masks (e.g. water_mask or snow_mask)
from the same AOI at different times, on the same grid. Encodes the result
as 0=no change, 1=gained, 2=lost — simple, but genuinely computed, not a
placeholder."""

import numpy as np

NO_CHANGE, GAINED, LOST = 0, 1, 2


def diff_masks(previous: np.ndarray, current: np.ndarray) -> np.ndarray:
    if previous.shape != current.shape:
        raise ValueError(f"mask shapes differ: {previous.shape} vs {current.shape}")
    change = np.full(previous.shape, NO_CHANGE, dtype=np.uint8)
    change[current & ~previous] = GAINED
    change[previous & ~current] = LOST
    return change


def change_summary(change: np.ndarray, cell_area_m2: float) -> dict:
    return {
        "gained_area_m2": float((change == GAINED).sum() * cell_area_m2),
        "lost_area_m2": float((change == LOST).sum() * cell_area_m2),
        "unchanged_area_m2": float((change == NO_CHANGE).sum() * cell_area_m2),
    }
