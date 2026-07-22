"""Pure math for the hydrology layer: drainage density from a DEM-derived
stream network, a real SCS Curve Number (USDA TR-55) runoff estimate from
real land cover + a simplified soil-texture-based hydrologic soil group, a
disclosed toe-erosion heuristic, a physically-grounded active-layer
thaw-depth model (simplified Stefan equation), and a composite flash-flood
susceptibility index built the same weighted-normalization way as
glof_risk_engine."""

import numpy as np

# Typical thawed (unfrozen) mineral-soil thermal conductivity end-members,
# W/(m*K) -- representative literature values (Farouki 1981, "Thermal
# Properties of Soils", CRREL Monograph 81-1), NOT measured for this
# corridor's actual soil. Real conductivity depends on mineralogy, porosity,
# and saturation in ways a texture-only blend can't capture -- disclosed
# simplification, revisit if real thermal-probe data ever exists to
# calibrate against.
_THERMAL_CONDUCTIVITY_SAND_W_MK = 2.0
_THERMAL_CONDUCTIVITY_CLAY_W_MK = 1.4
_THERMAL_CONDUCTIVITY_SILT_W_MK = 1.6

SECONDS_PER_DAY = 86400.0
LATENT_HEAT_FUSION_WATER_J_KG = 334_000.0

# SCS Curve Numbers (AMC II, "good condition"), USDA TR-55 Table 2-2a,
# widely reproduced in the hydrology literature. Land-use categories are
# collapsed to match ESA WorldCover's classes (a real, disclosed
# simplification -- TR-55 has finer categories than a global land-cover
# product can distinguish).
_CN_TABLE: dict[str, dict[str, int]] = {
    "woods": {"A": 30, "B": 55, "C": 70, "D": 77},
    "brush": {"A": 35, "B": 56, "C": 70, "D": 77},
    "pasture": {"A": 39, "B": 61, "C": 74, "D": 80},
    "row_crops": {"A": 67, "B": 78, "C": 85, "D": 89},
    "fallow": {"A": 77, "B": 86, "C": 91, "D": 94},
    "urban": {"A": 89, "B": 92, "C": 94, "D": 95},
    "water": {"A": 100, "B": 100, "C": 100, "D": 100},
}

# ESA WorldCover class code -> TR-55 land-use category (see land_cover.py's
# CLASS_LABELS for the code->label mapping this is keyed against).
_WORLDCOVER_TO_LANDUSE: dict[int, str] = {
    10: "woods",
    20: "brush",
    30: "pasture",
    40: "row_crops",
    50: "urban",
    60: "fallow",
    70: "water",  # snow/ice: treated as impervious/all-runoff, same convention as water
    80: "water",
    90: "water",  # herbaceous wetland: saturated soil, high runoff, water-like
    95: "woods",  # mangroves: forested wetland, closer to woods than bare fallow
    100: "fallow",  # moss/lichen: sparse cover, closer to bare/fallow
}


def hydrologic_soil_group(clay_pct: float) -> str:
    """A simplified, disclosed proxy for USDA Hydrologic Soil Group from
    clay fraction alone (the official HSG lookup uses full soil-series
    classification, which SoilGrids' clay/sand/silt fractions approximate
    but don't replace) -- higher clay -> lower infiltration -> higher-runoff
    group, the standard real relationship this proxy is built on."""
    if clay_pct < 15:
        return "A"
    if clay_pct < 25:
        return "B"
    if clay_pct < 40:
        return "C"
    return "D"


def runoff_curve_number(worldcover_class_code: int, hsg: str) -> int:
    land_use = _WORLDCOVER_TO_LANDUSE.get(worldcover_class_code)
    if land_use is None:
        raise ValueError(f"unrecognized ESA WorldCover class code: {worldcover_class_code}")
    return _CN_TABLE[land_use][hsg]


def runoff_potential_category(curve_number: int) -> str:
    if curve_number < 60:
        return "low"
    if curve_number < 75:
        return "moderate"
    if curve_number < 85:
        return "high"
    return "very_high"


def drainage_density_km_km2(stream_mask: np.ndarray, cell_size_m: float, area_m2: float) -> float:
    """Standard raster approximation: total stream length ~= (number of
    1px-wide skeleton cells) x cell size -- the same convention used to
    vectorize dem_hydrology's stream_mask elsewhere in this codebase."""
    if area_m2 <= 0:
        return 0.0
    stream_length_m = float(stream_mask.sum()) * cell_size_m
    area_km2 = area_m2 / 1_000_000.0
    return (stream_length_m / 1000.0) / area_km2


def toe_erosion_proxy(distance_to_river_m: float, mean_slope_deg: float, max_slope_deg: float = 60.0) -> float:
    """A disclosed heuristic (0-1), not a calibrated fluvial-erosion model:
    higher when a steep slope sits directly adjacent to an active channel.
    Real physical basis (steep slopes near active channels are more exposed
    to toe undermining) but the exact falloff shape is a modeling choice,
    not a fitted curve -- revisit once real InSAR/historical-event data
    exists to calibrate against."""
    slope_factor = min(max(mean_slope_deg, 0.0), max_slope_deg) / max_slope_deg
    proximity_factor = 1.0 / (1.0 + max(distance_to_river_m, 0.0) / 1000.0)
    return slope_factor * proximity_factor


def thermal_conductivity_w_mk(clay_pct: float, sand_pct: float, silt_pct: float) -> float:
    """Disclosed heuristic, not a measured value: thawed-soil thermal
    conductivity as a texture-weighted **geometric** mean of the sand/clay/
    silt end-members above -- geometric, not arithmetic, because heat
    conduction through a heterogeneous particulate medium behaves like
    series/parallel resistive pathways, not additive mixing (Johansen 1975;
    Farouki 1981's de-Vries-lineage mixing models both use this convention).
    An arithmetic blend would systematically overstate k_t relative to this,
    since AM >= GM for the same weights/values.

    `clay_pct`/`sand_pct`/`silt_pct` need not sum to exactly 100 (SoilGrids
    also reports organic carbon, so the three texture fractions alone
    usually sum a little under 100) -- normalized here by their own sum so
    the exponents (fractions) still sum to 1."""
    total = clay_pct + sand_pct + silt_pct
    if total <= 0:
        raise ValueError("clay_pct + sand_pct + silt_pct must be positive")
    f_clay, f_sand, f_silt = clay_pct / total, sand_pct / total, silt_pct / total
    return (
        _THERMAL_CONDUCTIVITY_SAND_W_MK**f_sand
        * _THERMAL_CONDUCTIVITY_CLAY_W_MK**f_clay
        * _THERMAL_CONDUCTIVITY_SILT_W_MK**f_silt
    )


def active_layer_thaw_depth_m(
    thawing_index_degree_days: float,
    thermal_conductivity_w_mk: float,
    dry_bulk_density_kg_m3: float,
    volumetric_water_content: float,
    latent_heat_j_kg: float = LATENT_HEAT_FUSION_WATER_J_KG,
) -> float:
    """Simplified Stefan equation: z = sqrt(2 * k_t * I / (L * rho_dry * w)),
    the standard first-order estimate of seasonal active-layer thaw depth
    from a surface thawing index -- real physical basis (as permafrost
    degrades, the thickening active layer releases bound water at the
    permafrost table, an impermeable sliding plane), but the constants below
    are disclosed literature end-members, not calibrated for this corridor.

    Unit derivation (get this wrong and the result is silently ~294x off,
    not an exception):
      - k_t is W/(m*K) = J/(s*m*K). For k_t*I/(L*rho) to reduce to m^2, the
        thawing index I must be in degree-SECONDS (K*s), not degree-days.
        `thawing_index_degree_days` (the caller's raw sum of daily positive
        mean-temperature-in-C, i.e. degree-days) is converted here via
        `* SECONDS_PER_DAY` -- do not pre-convert at the call site, this is
        the one place that conversion should happen.
      - `L * rho_dry * w` (not `L * rho_dry` alone) is the correct
        volumetric latent heat of the water/ice actually present in the
        soil: L (J/kg, water) * dry bulk density (kg/m3) * volumetric water
        content (dimensionless m3/m3 fraction). Using dry bulk density alone
        would implicitly assume the soil is 100% ice by mass.

    Returns depth in meters. Raises ValueError for non-positive thawing
    index/conductivity/density/water-content (thaw depth is undefined, not
    zero, when there's nothing to thaw with)."""
    if thawing_index_degree_days <= 0:
        raise ValueError("thawing_index_degree_days must be positive -- no thawing occurred")
    if thermal_conductivity_w_mk <= 0 or dry_bulk_density_kg_m3 <= 0 or volumetric_water_content <= 0:
        raise ValueError("thermal_conductivity_w_mk, dry_bulk_density_kg_m3, and volumetric_water_content must be positive")
    thawing_index_degree_seconds = thawing_index_degree_days * SECONDS_PER_DAY
    volumetric_latent_heat_j_m3 = latent_heat_j_kg * dry_bulk_density_kg_m3 * volumetric_water_content
    return float(np.sqrt(2.0 * thermal_conductivity_w_mk * thawing_index_degree_seconds / volumetric_latent_heat_j_m3))


# Disclosed literature end-members for the clay-content -> friction-angle
# linear approximation below, not a fitted curve: clean sand/granular
# colluvium sits around 35-38 deg (angular/rounded grains interlock via
# friction alone), plastic clay around 20-22 deg (platy clay minerals slide
# past each other more easily) -- the well-established qualitative
# direction in soil mechanics (e.g. Terzaghi, Peck & Mesri, "Soil Mechanics
# in Engineering Practice"; NAVFAC DM-7 design tables), simplified here to
# one linear interpolation between those two end-members rather than a
# full USCS classification lookup, since SoilGrids gives a continuous clay
# fraction, not a discrete soil class.
_FRICTION_ANGLE_SAND_DEG = 37.0
_FRICTION_ANGLE_CLAY_DEG = 21.0

# Disclosed literature-anchored linear approximation: cohesion increases
# with clay content (electrochemical particle-to-particle bonding clay
# minerals exhibit and sand doesn't) and, secondarily, with organic content
# (root/organic-matter binding contributes real apparent cohesion in the
# shallow colluvial mantle this model targets). Bounded at 25 kPa -- typical
# upper end cited for shallow, failure-prone colluvial/residual soil in
# infinite-slope susceptibility screening (deep, heavily overconsolidated
# clays can exceed this, but aren't the shallow slip surfaces this factor
# targets); clean sand's cohesion floors at ~0.
_COHESION_PER_CLAY_PCT_KPA = 0.15
_COHESION_PER_SOC_G_KG_KPA = 0.02
_MAX_COHESION_KPA = 25.0


def effective_friction_angle_deg(clay_pct: float) -> float:
    """Disclosed heuristic (not measured): linear interpolation between the
    sand/clay friction-angle end-members above, by real SoilGrids clay
    fraction. `clay_pct` is clamped to [0, 100] before interpolating --
    SoilGrids' own real depth-averaged values occasionally read slightly
    outside that range at the edges of its confidence interval."""
    clay_fraction = min(max(clay_pct, 0.0), 100.0) / 100.0
    return _FRICTION_ANGLE_SAND_DEG + clay_fraction * (_FRICTION_ANGLE_CLAY_DEG - _FRICTION_ANGLE_SAND_DEG)


def effective_cohesion_kpa(clay_pct: float, soc_g_kg: float) -> float:
    """Disclosed heuristic (not measured): a clay-content term plus a
    smaller organic-carbon term, summed and capped -- see this module's
    comment above the end-member constants for the physical reasoning and
    literature anchoring. Negative real inputs (shouldn't occur for a real
    SoilGrids reading, but not assumed) are clamped to 0 first."""
    clay_term = max(clay_pct, 0.0) * _COHESION_PER_CLAY_PCT_KPA
    soc_term = max(soc_g_kg, 0.0) * _COHESION_PER_SOC_G_KG_KPA
    return min(clay_term + soc_term, _MAX_COHESION_KPA)


def infinite_slope_factor_of_safety(
    slope_deg: float,
    depth_m: float,
    saturation_ratio: float,
    friction_angle_deg: float,
    cohesion_kpa: float,
    soil_unit_weight_kn_m3: float = 18.0,
    water_unit_weight_kn_m3: float = 9.81,
) -> float:
    """Standard infinite-slope stability factor of safety (Skempton &
    DeLory 1957 lineage; the same partially-saturated form used by
    GIS-based shallow-landslide susceptibility models like SHALSTAB/SINMAP):

        FS = [c' + (gamma - m*gamma_w)*z*cos^2(beta)*tan(phi')]
             / [gamma*z*sin(beta)*cos(beta)]

    `depth_m` (z) is the depth to the potential failure plane -- this
    module's `active_layer_thaw_depth_m` for the permafrost-table case (see
    that function's docstring: "an impermeable sliding plane"), `beta` is
    slope angle, `saturation_ratio` (m, 0-1) is the fraction of that depth
    that's saturated, `phi'`/`c'` are the effective friction angle/cohesion
    (real per-point values from `effective_friction_angle_deg`/
    `effective_cohesion_kpa` where real SoilGrids texture exists, disclosed
    defaults otherwise -- see `backtest._historical_slope_stability_factor`).

    FS < 1 means the driving (gravity) shear stress already exceeds the
    resisting shear strength -- theoretically already failing. FS > ~1.5 is
    a conventional "stable" engineering threshold; this function returns
    the raw ratio, not a boolean, so a caller can normalize it continuously
    rather than lose information at an arbitrary cutoff.

    `soil_unit_weight_kn_m3`/`water_unit_weight_kn_m3` default to typical
    moist-soil/water values (18 kN/m3, 9.81 kN/m3) -- real per-point unit
    weight isn't derivable from SoilGrids' texture/bulk-density fields
    without a separate calibrated relationship, so this stays a disclosed
    constant rather than a second heuristic stacked on the first.

    Depth is clamped to a small positive floor (never exactly 0, which
    would make this a division by zero) -- a real `depth_m=0` means no
    failure-plane depth is defined at all, which the caller should treat
    as "not computable" rather than passing 0 in here."""
    beta = np.radians(slope_deg)
    phi = np.radians(friction_angle_deg)
    z = max(depth_m, 1e-3)
    m = min(max(saturation_ratio, 0.0), 1.0)
    numerator = cohesion_kpa + (soil_unit_weight_kn_m3 - m * water_unit_weight_kn_m3) * z * np.cos(beta) ** 2 * np.tan(phi)
    denominator = soil_unit_weight_kn_m3 * z * np.sin(beta) * np.cos(beta)
    if denominator <= 0:
        return float("inf")  # flat ground (beta=0): no gravity-driven shear component, infinitely stable by this formula
    return float(numerator / denominator)


def flash_flood_susceptibility_index(
    rainfall_7d_mm: float | None,
    drainage_density: float | None,
    mean_slope_deg: float | None,
    curve_number: int | None,
) -> tuple[float, float]:
    """Same weighted-normalization pattern as glof_risk_engine: every factor
    not actually available stays out of the score (rescaled over what's
    present) rather than defaulted to 0. Returns (score_0_100, confidence_pct).
    Normalization breakpoints are disclosed v1 defaults, not fitted -- revisit
    once real flood events exist for this corridor to calibrate against."""
    factors = {
        "rainfall_7d_mm": (rainfall_7d_mm, 0.0, 150.0, 0.30),
        "drainage_density": (drainage_density, 0.0, 5.0, 0.25),
        "mean_slope_deg": (mean_slope_deg, 0.0, 45.0, 0.20),
        "curve_number": (curve_number, 40.0, 95.0, 0.25),
    }
    total_weight = sum(w for _, _, _, w in factors.values())
    available_weight = 0.0
    weighted_sum = 0.0
    for raw, low, high, weight in factors.values():
        if raw is None:
            continue
        normalized = min(max((raw - low) / (high - low), 0.0), 1.0)
        weighted_sum += weight * normalized
        available_weight += weight

    if available_weight == 0:
        return 0.0, 0.0
    score = 100.0 * weighted_sum / available_weight
    confidence_pct = 100.0 * available_weight / total_weight
    return score, confidence_pct
