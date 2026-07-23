"""Real active-layer thaw-depth reconstruction (simplified Stefan equation),
shared by both the historical backtest (`backtest.py`, an arbitrary past
`event_date`) and live scoring (`service.py`, `event_date=now`) -- moved out
of `backtest.py` into this leaf module specifically so `service.py` can
import it without a circular dependency (`backtest.py` already imports
several live-factor helpers *from* `service.py`, so the reverse import
would fail)."""

import asyncio
from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models.aoi import AOI
from app.ingestion.era5 import (
    _cached_file_has_soil_moisture,
    _extract_daily_temperatures_c_multi,
    _fetch_era5_month,
    _grid_cell,
    _months_between,
)
from app.ingestion.soilgrids import fetch_soilgrids_for_aoi
from app.plugins.hydrology_analysis.core import (
    active_layer_thaw_depth_m,
    effective_cohesion_kpa,
    effective_friction_angle_deg,
    infinite_slope_factor_of_safety,
    thermal_conductivity_w_mk,
)
from app.plugins.hydrology_analysis.soil_moisture_proxy import apply_fitted_proxy, soil_moisture_proxy_index

# Antecedent thawing-index window for the active-layer thaw-depth model
# (replaces the old freeze_thaw_frequency surface-cycle-count factor, see
# `historical_thaw_depth`) -- a disclosed tractability simplification (a
# fixed antecedent window, not true thaw-onset detection, which would need
# ~2x this many ERA5 fetches per point for a heuristic that isn't clearly
# more correct, just more complex/expensive).
THAWING_INDEX_LOOKBACK_DAYS = 90

# Disclosed DEFAULT (not data-fitted) linear scale mapping the soil-moisture
# proxy's raw [0,1] index onto the same real-world volumetric-water-content
# range this codebase already uses for `soil_moisture` elsewhere
# (config/corridors/*.yaml's landslide_hazard_thresholds: 0.05-0.45) -- used
# only when a real, data-anchored fit isn't feasible for a given run (e.g.
# the corridor backtest rarely has >=2 real SMAP readings to fit
# `fit_proxy_to_smap` against, and live scoring never fits one at all). The
# regional calibration's patch script fits a real, anchored scale instead
# wherever it has enough real (proxy, real_smap) pairs -- see
# `scripts/patch_landslide_training_rows.py`.
DEFAULT_PROXY_SCALE = (0.40, 0.05)  # (slope, intercept)


async def historical_era5_soil_moisture(lat: float, lon: float, event_date: datetime) -> float | None:
    """Real ERA5 reanalysis soil moisture (`volumetric_soil_water_layer_1`,
    0-7cm depth) for `event_date`'s own real day -- a real fallback for
    `backtest._historical_soil_moisture` when real SMAP coverage doesn't
    reach this date (SMAP launched 2015-01-31; ERA5 reanalysis goes back to
    1940, so this reaches every real COOLR event this codebase has ever
    trained against). No lookback/gap-search needed unlike SMAP's real
    orbital-revisit gaps -- ERA5 is a continuous reanalysis with a real
    value for every real day in its record, so a single (grid cell, month)
    fetch either has the day or the whole month genuinely failed.

    Coarser than SMAP (this dataset's real ~31km grid vs SMAP's ~9km) and
    model-derived rather than a direct satellite retrieval -- a real,
    disclosed downgrade in precision, not a fabricated substitute; see
    `_historical_soil_moisture`'s `real_era5_reanalysis` vs `real_smap`
    source label. Shares the exact same on-disk (grid cell, month) cache
    file `historical_thaw_depth` writes -- calling both for the same point/
    month is a cache hit on the second call, not a duplicate real request."""
    settings = get_settings()
    grid_lat, grid_lon = _grid_cell(lat, lon)
    day = event_date.date()
    out_path = Path(settings.data_dir) / "_era5_cache" / "monthly" / f"{grid_lat}_{grid_lon}_{day.year}-{day.month:02d}.nc"
    try:
        # A cache file from before soil moisture was added to the request
        # (real, live-verified: this exact scenario, since `historical_thaw_depth`
        # already populated this cache for the same (grid cell, month) pairs
        # under the old temperature-only request) would otherwise look like
        # a real cache hit and silently report "no soil moisture data" for
        # every day in it -- force a real re-fetch instead.
        if not out_path.exists() or not _cached_file_has_soil_moisture(out_path):
            await asyncio.to_thread(_fetch_era5_month, grid_lat, grid_lon, day.year, day.month, out_path)
        daily_stats = _extract_daily_temperatures_c_multi(out_path, lat, lon)
    except Exception:  # noqa: BLE001 -- one month's real ERA5 failure shouldn't propagate to the caller
        return None
    stats = daily_stats.get(day)
    return stats.get("soil_moisture_m3m3") if stats else None


async def historical_thaw_depth(
    db: AsyncSession,
    aoi: AOI,
    lat: float,
    lon: float,
    event_date: datetime,
    rainfall: dict,
    real_soil_moisture: float | None,
    proxy_scale: tuple[float, float] | None = None,
    forecast_daily_mean_c: dict | None = None,
) -> tuple[float | None, str, float | None]:
    """Real active-layer thaw depth (simplified Stefan equation) -- replaces
    the old surface freeze-thaw-cycle-count factor with a physically-
    grounded model: as permafrost degrades, the seasonal active layer
    thickens, releasing bound water at the permafrost table (an impermeable
    sliding plane) that raises pore-water pressure and lowers effective
    shear strength. See `hydrology_analysis.core.active_layer_thaw_depth_m`
    for the full physics/unit derivation.

    `event_date` is not necessarily historical despite the function's
    original name -- `service.py`'s live `gather_factors()` calls this with
    `event_date=datetime.now(timezone.utc)` for real corridor segments, and
    everything below (the antecedent ERA5 window, SoilGrids texture fetch,
    moisture handling) works identically either way; only the on-disk ERA5
    cache path differs by which real months get requested.

    Sums a THAWING_INDEX_LOOKBACK_DAYS antecedent thawing index (degree-days
    above 0C) using the exact same raw CDS fetch primitives/on-disk cache as
    the factor this replaces, then combines it with real SoilGrids texture/
    bulk density and soil moisture -- real SMAP if `real_soil_moisture` is
    given, else a disclosed antecedent-moisture proxy (real if `proxy_scale`
    was fit against real SMAP pairs elsewhere in the same run, otherwise a
    disclosed default scale -- see `DEFAULT_PROXY_SCALE`).

    Returns (depth_in_meters_or_None, data_source_label, raw_proxy_index).
    The raw proxy index is returned even when `real_soil_moisture` was used
    for the actual depth (not the proxy) -- multi-point callers (the
    regional calibration's patch script) collect (proxy_index,
    real_soil_moisture) pairs across a whole run to fit a real, anchored
    `proxy_scale` via `fit_proxy_to_smap`, and can only do that for points
    where both a real reading and a computable proxy exist.

    ERA5 is fetched in batched monthly requests (`_fetch_era5_month`), not
    one request per day -- CDS's own docs recommend fewer, larger requests
    (queuing is penalized per-request, not per-field), and the 90-day window
    only ever spans ~3-4 real CDS requests this way instead of 90.

    `forecast_daily_mean_c`, when given (the landslide hazard engine's
    forecast path only -- `service.py`'s `_freeze_thaw_depth_m_forecast`),
    is a real {date: mean_temperature_c} fallback sourced from Open-Meteo's
    own forecast temperature, used only for days this window can't find in
    the ERA5 *reanalysis* cache -- which, when `event_date` is in the future,
    is every day between now and `event_date` (ERA5 has no future values).
    Still the nearest real number available for that day, not a fabricated
    one; days ERA5 genuinely has (the past portion of the window) are
    unaffected."""
    settings = get_settings()
    grid_lat, grid_lon = _grid_cell(lat, lon)
    window_start = (event_date - timedelta(days=THAWING_INDEX_LOOKBACK_DAYS)).date()
    window_end = (event_date - timedelta(days=1)).date()

    daily_stats: dict = {}
    for year, month in _months_between(window_start, window_end):
        out_path = Path(settings.data_dir) / "_era5_cache" / "monthly" / f"{grid_lat}_{grid_lon}_{year}-{month:02d}.nc"
        try:
            if not out_path.exists():
                await asyncio.to_thread(_fetch_era5_month, grid_lat, grid_lon, year, month, out_path)
            daily_stats.update(_extract_daily_temperatures_c_multi(out_path, lat, lon))
        except Exception:  # noqa: BLE001 -- one missing/failed month shouldn't abort the whole factor
            continue

    thawing_index_degree_days = 0.0
    any_real_day = False
    most_recent_mean_c: float | None = None
    for offset in range(1, THAWING_INDEX_LOOKBACK_DAYS + 1):
        day = (event_date - timedelta(days=offset)).date()
        stats = daily_stats.get(day)
        mean_c = stats["mean_c"] if stats is not None else None
        if mean_c is None and forecast_daily_mean_c:
            mean_c = forecast_daily_mean_c.get(day)
        if mean_c is None:
            continue
        any_real_day = True
        thawing_index_degree_days += max(mean_c, 0.0)
        if offset == 1:
            most_recent_mean_c = mean_c

    proxy_index = soil_moisture_proxy_index(
        rainfall.get("rainfall_7d"), rainfall.get("monthly_rainfall_anomaly"), None, most_recent_mean_c,
    )

    if not any_real_day or thawing_index_degree_days <= 0:
        return None, "tier2_not_built", proxy_index

    try:
        soil = await fetch_soilgrids_for_aoi(db, aoi)
    except Exception:  # noqa: BLE001 -- one AOI's SoilGrids failure shouldn't abort the whole factor
        return None, "tier2_not_built", proxy_index
    if soil.clay_pct is None or soil.sand_pct is None or soil.silt_pct is None or soil.bdod_kg_dm3 is None:
        return None, "tier2_not_built", proxy_index

    if real_soil_moisture is not None:
        water_content, moisture_source = real_soil_moisture, "real_smap"
    else:
        if proxy_index is None:
            return None, "tier2_not_built", proxy_index
        slope, intercept = proxy_scale or DEFAULT_PROXY_SCALE
        water_content = apply_fitted_proxy(proxy_index, slope, intercept)
        moisture_source = "modeled_proxy_fitted_scale" if proxy_scale is not None else "modeled_proxy_default_scale"

    k_t = thermal_conductivity_w_mk(soil.clay_pct, soil.sand_pct, soil.silt_pct)
    dry_bulk_density_kg_m3 = soil.bdod_kg_dm3 * 1000.0  # SoilProperties.bdod_kg_dm3 -> kg/m3
    try:
        depth_m = active_layer_thaw_depth_m(thawing_index_degree_days, k_t, dry_bulk_density_kg_m3, water_content)
    except ValueError:
        return None, "tier2_not_built", proxy_index
    return depth_m, f"historical_era5_cds_query+{moisture_source}", proxy_index


# Disclosed defaults for `historical_slope_stability_factor`, used only
# where a real per-point input is missing -- same "real None or a disclosed
# default, never a silent fabrication" posture as `DEFAULT_PROXY_SCALE`
# above. DEFAULT_FRICTION_ANGLE_DEG sits at the midpoint of
# `hydrology_analysis.core`'s sand/clay end-members (not anchored to either
# extreme, since no real texture reading is what triggers this default);
# DEFAULT_COHESION_KPA matches `toe_erosion_proxy`'s own disclosed shallow-
# colluvium default. DEFAULT_SATURATION_RATIO sits mid-range of this
# corridor's own `soil_moisture` threshold band (0.05-0.45 m3/m3) divided
# by SOIL_POROSITY_ASSUMED.
DEFAULT_FRICTION_ANGLE_DEG = 30.0
DEFAULT_COHESION_KPA = 5.0
DEFAULT_SATURATION_RATIO = 0.30
# Typical porosity for a shallow colluvial/residual soil mantle (disclosed
# literature-typical value, not measured) -- converts SMAP's real
# volumetric water content (m3 water / m3 total soil) into the saturation
# ratio (m3 water / m3 pore space) `infinite_slope_factor_of_safety` needs.
SOIL_POROSITY_ASSUMED = 0.45


async def historical_slope_stability_factor(
    db: AsyncSession, aoi: AOI, slope_deg: float | None, depth_m: float | None, soil_moisture: float | None,
) -> tuple[float | None, str]:
    """Real infinite-slope factor of safety
    (`hydrology_analysis.core.infinite_slope_factor_of_safety`) combining
    slope, this point's real active-layer thaw depth as the potential
    failure-plane depth (see `historical_thaw_depth`'s docstring: the
    permafrost table is treated as an impermeable sliding plane), and
    moisture -- using real per-point SoilGrids texture for friction angle/
    cohesion where available, not one fixed literature constant applied to
    every point regardless of actual geology (see `hydrology_analysis.core`'s
    `effective_friction_angle_deg`/`effective_cohesion_kpa` for why that
    matters: a first prototype using fixed constants for the whole training
    sample showed ~no separation between real landslide and pseudo-absence
    points, AUC 0.512 -- barely above chance -- specifically *because* it
    couldn't express real point-to-point geological variation).

    Moved here from `backtest.py` (kept as `_historical_slope_stability_factor`
    alias there for existing call sites) for the same reason `historical_
    thaw_depth` was: `service.py`'s live scoring path needs it too (the
    shadow Gradient Boosting score's `slope_stability_factor` input), and
    `backtest.py` already imports several live-factor helpers *from*
    `service.py`, so the reverse import would be circular.

    Reuses `fetch_soilgrids_for_aoi` -- idempotent by `aoi_id`, so this is a
    cheap DB read when that row already exists (the common case, since this
    is normally called alongside `historical_thaw_depth` for the same AOI),
    a real rate-limited ISRIC fetch only when it doesn't.

    Returns (None, "missing_slope_or_depth") -- real, disclosed
    unavailability, never fabricated -- when slope or depth themselves
    aren't available; there's no failure-plane depth to reason about
    without a real thaw-depth estimate. Missing texture/moisture inputs
    fall back to the disclosed defaults above rather than also returning
    None, since a fully-defaulted FS is still a real (if less precise)
    engineering estimate, unlike a genuinely absent depth."""
    if slope_deg is None or depth_m is None:
        return None, "missing_slope_or_depth"

    try:
        soil = await fetch_soilgrids_for_aoi(db, aoi)
    except Exception:  # noqa: BLE001 -- one AOI's SoilGrids failure shouldn't block this factor; falls back to defaults
        soil = None

    if soil is not None and soil.clay_pct is not None and soil.soc_g_kg is not None:
        friction_angle_deg = effective_friction_angle_deg(soil.clay_pct)
        cohesion_kpa = effective_cohesion_kpa(soil.clay_pct, soil.soc_g_kg)
        texture_source = "real_soilgrids_texture"
    else:
        friction_angle_deg, cohesion_kpa = DEFAULT_FRICTION_ANGLE_DEG, DEFAULT_COHESION_KPA
        texture_source = "disclosed_default_geotechnical_constants"

    if soil_moisture is not None:
        saturation_ratio = min(max(soil_moisture / SOIL_POROSITY_ASSUMED, 0.0), 1.0)
        moisture_source = "real_smap"
    else:
        saturation_ratio = DEFAULT_SATURATION_RATIO
        moisture_source = "disclosed_default_saturation"

    fs = infinite_slope_factor_of_safety(slope_deg, depth_m, saturation_ratio, friction_angle_deg, cohesion_kpa)
    return fs, f"{texture_source}+{moisture_source}"
