"""A disclosed antecedent-moisture proxy for `active_layer_thaw_depth_m`'s
volumetric-water-content input, needed because real SMAP soil moisture is
only available for a real minority of historical/training points (23% in
the `kkh172v1` regional calibration run) -- leaving the other ~77% with an
undefined latent-heat term would gut the new thaw-depth factor's
availability. This is a real, disclosed proxy model, not a substitute for
real SMAP: it's built from already-~100%-available inputs (recent rainfall,
rainfall anomaly, topographic wetness, temperature) and explicitly ANCHORED
against real SMAP readings wherever both exist in a given run, rather than
used as an arbitrary unfitted heuristic. Callers should record which source
(`real_smap` vs `modeled_proxy`) was used per point, same as every other
"disclose what's real vs. derived" pattern in this codebase."""

import numpy as np

from app.plugins.glof_risk_engine.core import normalize

# Disclosed weights for the raw proxy index, not fitted -- rainfall
# recency/anomaly given the most weight (most direct evidence of recent
# wetting), topographic wetness index next (real physical basis: TWI is a
# standard proxy for where water accumulates), temperature least (only a
# weak evapotranspiration-driven dryness signal). Same weighted-
# normalization pattern already used by `flash_flood_susceptibility_index`
# in this module.
_PROXY_WEIGHTS = {
    "rainfall_7d": 0.35,
    "monthly_rainfall_anomaly": 0.25,
    "twi": 0.25,
    "temperature_dryness": 0.15,
}

# Same normalization bounds already used for these raw values elsewhere in
# this codebase (config/corridors/thakot_dasu_kkh.yaml's
# landslide_hazard_thresholds), reused here for consistency rather than
# inventing new arbitrary ones.
_RAINFALL_7D_LOW, _RAINFALL_7D_HIGH = 0.0, 200.0
_MONTHLY_ANOMALY_LOW, _MONTHLY_ANOMALY_HIGH = -30.0, 100.0
_TWI_LOW, _TWI_HIGH = 3.0, 12.0
# Temperature range disclosed as a broad HMA seasonal/elevation span, not
# corridor-specific measured extremes.
_TEMP_LOW_C, _TEMP_HIGH_C = -10.0, 30.0

# Physical clamp for volumetric water content (m3/m3) -- soil porosity
# rarely exceeds ~0.5-0.6, and a fitted linear scale could otherwise
# extrapolate outside a physically meaningful range for extreme proxy inputs.
MIN_VOLUMETRIC_WATER_CONTENT = 0.01
MAX_VOLUMETRIC_WATER_CONTENT = 0.6


def soil_moisture_proxy_index(
    rainfall_7d_mm: float | None,
    monthly_rainfall_anomaly_pct: float | None,
    twi: float | None,
    mean_temp_c: float | None,
) -> float | None:
    """Raw antecedent-moisture index in [0, 1] (wetter -> higher), before
    anchoring to real SMAP units -- see `fit_proxy_to_smap`/
    `apply_fitted_proxy` for that second step. Not itself a volumetric water
    content value.

    Same "rescale over available factors" pattern as
    `flash_flood_susceptibility_index` in this module: `twi` in particular
    isn't computed at all by the corridor backtest's real-event path (only
    the regional training pipeline extracts it), so this must degrade
    gracefully rather than require every input. Returns `None` only if
    *nothing* is available (nothing to rescale over)."""
    factors = {
        "rainfall_7d": (rainfall_7d_mm, _RAINFALL_7D_LOW, _RAINFALL_7D_HIGH, False),
        "monthly_rainfall_anomaly": (monthly_rainfall_anomaly_pct, _MONTHLY_ANOMALY_LOW, _MONTHLY_ANOMALY_HIGH, False),
        "twi": (twi, _TWI_LOW, _TWI_HIGH, False),
        # Inverted: warmer -> more evapotranspiration -> drier, so
        # temperature's *wetness* contribution is (1 - normalized_temperature).
        "temperature_dryness": (mean_temp_c, _TEMP_LOW_C, _TEMP_HIGH_C, True),
    }
    available_weight = 0.0
    weighted_sum = 0.0
    for name, (raw, low, high, invert) in factors.items():
        if raw is None:
            continue
        wetness = normalize(raw, low, high)
        if invert:
            wetness = 1.0 - wetness
        weighted_sum += _PROXY_WEIGHTS[name] * wetness
        available_weight += _PROXY_WEIGHTS[name]

    if available_weight == 0:
        return None
    return weighted_sum / available_weight


def fit_proxy_to_smap(paired_proxy_and_real: list[tuple[float, float]]) -> tuple[float, float]:
    """Ordinary least-squares (slope, intercept) mapping the raw [0,1] proxy
    index onto real SMAP volumetric-water-content units, fit on whatever
    points in a given run have BOTH a real SMAP reading and a computable
    proxy -- this is what makes the proxy a real, anchored estimate instead
    of an arbitrary unitless heuristic. Needs at least 2 paired points with
    non-zero variance in the proxy values; raises ValueError otherwise (a
    real degenerate-input case, not one to silently paper over -- callers
    with too few paired points should fall back to a disclosed default
    rather than call this)."""
    if len(paired_proxy_and_real) < 2:
        raise ValueError("need at least 2 paired (proxy, real_smap) points to fit a linear scale")
    proxy_values = np.array([p for p, _ in paired_proxy_and_real])
    real_values = np.array([r for _, r in paired_proxy_and_real])
    if np.ptp(proxy_values) == 0:
        raise ValueError("all proxy values identical -- cannot fit a meaningful linear scale")
    slope, intercept = np.polyfit(proxy_values, real_values, 1)
    return float(slope), float(intercept)


def apply_fitted_proxy(proxy_index: float, slope: float, intercept: float) -> float:
    """Applies the fitted (slope, intercept) to a raw proxy index, clamped
    to a physically valid volumetric-water-content range."""
    value = slope * proxy_index + intercept
    return max(MIN_VOLUMETRIC_WATER_CONTENT, min(MAX_VOLUMETRIC_WATER_CONTENT, value))
