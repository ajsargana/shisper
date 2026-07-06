"""Lake metrics: area/perimeter/centroid come directly from the segmented
polygon (already computed in the AOI's local projected CRS by
water_segmentation, so they're true metres, not degree-based approximations).

Volume has no bathymetric survey to work from, so v1 uses the empirical
area-volume power-law regression widely used in the GLOF literature for
moraine-dammed lakes lacking survey data (Huggel et al. 2002; the same
V = c * A^gamma form is used e.g. in Cook & Quincey's 2015 review of glacial
lake volume estimation methods). This is a real, citable classical method —
not a survey-grade measurement, and callers should treat it as an order-of-
magnitude estimate, which is exactly how it's used in the literature it comes
from."""

AREA_VOLUME_COEFFICIENT = 0.104
AREA_VOLUME_EXPONENT = 1.42


def estimate_volume_m3(area_m2: float) -> float:
    return AREA_VOLUME_COEFFICIENT * (area_m2**AREA_VOLUME_EXPONENT)


def pct_change(current: float, previous: float | None) -> float | None:
    if previous is None or previous == 0:
        return None
    return 100.0 * (current - previous) / previous
