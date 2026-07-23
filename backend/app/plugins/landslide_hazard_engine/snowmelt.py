"""Temperature-index snowmelt + rain-on-snow model.

Rain-on-snow (ROS) is the classic rapid-melt debris-flow trigger in the
glacier-fed Karakoram: warm rain falling on an existing snowpack releases far
more liquid water than the rain alone, saturating the slope in hours. Nothing
else in the hazard engine sees it -- the calibrated `soil_moisture` and
`rainfall_7d` factors are grid-cell quantities and the coarse NWP grid
elevation is often hundreds of metres off the true segment elevation, so the
grid's own rain/snow partition mis-classifies precip phase at the segment.

This module reconstructs the phase and the melt at the *true segment
elevation* using the one variable that pins the thermal profile:
`freezing_level_height` (the altitude of the 0 degC isotherm, real Open-Meteo
forecast output, captured in WeatherForecast.raw). The physics is the standard
temperature-index / degree-day approach (Hock 2003; WMO snowmelt-runoff
practice), not a fitted curve -- every constant below is a documented
literature value, disclosed as such.

The module is pure: it takes an ordered hourly series and returns physical
quantities (melt mm/day, liquid-water input mm/day, ROS event flag, peak SWE).
The service layer assembles the series (recent observed hours + forecast
hours) and decides the window; `scripts/landslide_training` consumes the raw
quantities as candidate features so a real weight can be *calibrated* rather
than guessed. `rain_on_snow_score` is a human-facing 0-100 summary only --
heuristic, uncalibrated, never folded into the calibrated `risk_level` (same
posture as `shadow_gb_score`); it exists to surface the signal while
calibration is pending.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

# Standard environmental lapse rate (degC per metre). Segment air temperature
# is derived from the freezing level -- T = 0 degC at `freezing_level_height`
# by definition, so T_segment = LAPSE * (freezing_level - elevation). This is
# the physically direct use of the freezing level and needs neither the grid
# air temperature nor the (unknown) grid elevation.
LAPSE_RATE_C_PER_M = 0.0065

# Dual-threshold rain/snow partition (US Army Corps SNOW-17 / Kienzle 2008
# style): all snow at/below T_ALL_SNOW, all rain at/above T_ALL_RAIN, linear
# rain fraction between. The ~+1 degC midpoint reflects that fresh precip
# turns fully to rain a couple of degrees above 0.
T_ALL_SNOW_C = -1.0
T_ALL_RAIN_C = 3.0

# Degree-day melt factor for seasonal snow (mm water-equivalent per degC per
# day). 3-6 is the accepted range (Hock 2003, Table 1); 4.0 is a mid value.
DDF_MM_PER_C_DAY = 4.0

# Rain-on-snow enhancement: warm rain advects sensible + latent heat into the
# pack, melting extra snow beyond the degree-day term. Expressed as extra melt
# per mm of rain falling on snow. 0.2 is a conservative value consistent with
# ROS energy-balance studies (the advected + condensation heat of a few degC
# rain melts ~0.1-0.3 mm snow per mm rain); only applied while SWE > 0.
ROS_MELT_PER_RAIN_MM = 0.2

# A ROS "event" is flagged when rain on an existing pack exceeds this in a
# single day -- below it the effect is negligible and not worth alarming on.
ROS_EVENT_RAIN_MM_DAY = 5.0

# Reference peak daily liquid-water input (rain + melt, mm/day) mapped to a
# full 100 on the summary score. ~50 mm/day of combined input to a saturated
# steep slope is a strong debris-flow driver. Heuristic display scaling only.
LIQUID_INPUT_REF_MM_DAY = 50.0

_HOURS_PER_DAY = 24.0


@dataclass(frozen=True)
class SnowSample:
    """One hourly step of the assembled series."""
    valid_at: datetime
    precipitation_mm: float | None
    freezing_level_m: float | None
    dt_hours: float = 1.0


@dataclass(frozen=True)
class SnowmeltResult:
    hours_used: int
    max_swe_mm: float
    total_melt_mm: float
    peak_daily_melt_mm: float
    peak_daily_liquid_input_mm: float  # rain + melt, the trigger-relevant water
    rain_on_snow_event: bool
    rain_on_snow_score: float | None  # 0-100 heuristic summary, None if no usable data


def segment_air_temperature_c(freezing_level_m: float, elevation_m: float) -> float:
    """Air temperature at `elevation_m`, from the freezing level and a standard
    lapse rate. Positive when the segment sits below the 0 degC isotherm."""
    return LAPSE_RATE_C_PER_M * (freezing_level_m - elevation_m)


def rain_fraction(temp_c: float) -> float:
    """Fraction of precipitation falling as rain at `temp_c` (0 = all snow,
    1 = all rain), linear across the [T_ALL_SNOW, T_ALL_RAIN] transition."""
    if temp_c <= T_ALL_SNOW_C:
        return 0.0
    if temp_c >= T_ALL_RAIN_C:
        return 1.0
    return (temp_c - T_ALL_SNOW_C) / (T_ALL_RAIN_C - T_ALL_SNOW_C)


def compute_snowmelt(
    samples: list[SnowSample], elevation_m: float, forecast_from: datetime | None = None,
) -> SnowmeltResult:
    """Evolve the snowpack hour by hour over `samples` (assumed time-ordered)
    and report melt / rain-on-snow statistics.

    SWE is initialised at 0 at the start of the series: snow that falls in the
    earlier (observed) part of the window builds the pack that later rain melts,
    so passing a real observed lead-in captures ROS on an antecedent pack. A
    genuinely pre-existing deep pack from before the window is not seen -- a
    disclosed underestimate, not a fabricated value.

    `forecast_from`, when given, restricts the *reported* peak statistics to
    samples at/after it (the forward-looking early-warning window) while the
    SWE state still evolves from the series start. Returns None-scored result
    when no sample carries both precipitation and a freezing level."""
    swe_mm = 0.0
    max_swe_mm = 0.0
    total_melt_mm = 0.0
    hours_used = 0
    ros_event = False

    # Accumulate rain / melt into daily buckets so the peak-daily figures are
    # real per-day totals, not per-hour rates masquerading as daily.
    day_melt: dict = {}
    day_liquid: dict = {}
    day_ros_rain: dict = {}

    for s in samples:
        if s.precipitation_mm is None or s.freezing_level_m is None:
            continue
        hours_used += 1
        dt_days = s.dt_hours / _HOURS_PER_DAY
        temp_c = segment_air_temperature_c(s.freezing_level_m, elevation_m)
        f_rain = rain_fraction(temp_c)
        precip = max(s.precipitation_mm, 0.0)
        rain_mm = f_rain * precip
        snow_mm = precip - rain_mm

        swe_mm += snow_mm

        # Degree-day melt, capped by available SWE.
        potential_melt = DDF_MM_PER_C_DAY * max(temp_c, 0.0) * dt_days
        # Rain-on-snow: warm rain on an existing pack melts extra snow.
        ros_melt = ROS_MELT_PER_RAIN_MM * rain_mm if swe_mm > 0.0 else 0.0
        melt_mm = min(potential_melt + ros_melt, swe_mm)
        swe_mm -= melt_mm
        max_swe_mm = max(max_swe_mm, swe_mm)

        in_window = forecast_from is None or s.valid_at >= forecast_from
        if in_window:
            total_melt_mm += melt_mm
            day = s.valid_at.date()
            day_melt[day] = day_melt.get(day, 0.0) + melt_mm
            day_liquid[day] = day_liquid.get(day, 0.0) + rain_mm + melt_mm
            # Only rain landing on an existing pack counts toward a ROS event.
            if swe_mm + melt_mm > 0.0:  # pack was present this step
                day_ros_rain[day] = day_ros_rain.get(day, 0.0) + rain_mm

    if hours_used == 0:
        return SnowmeltResult(0, 0.0, 0.0, 0.0, 0.0, False, None)

    peak_daily_melt = max(day_melt.values(), default=0.0)
    peak_daily_liquid = max(day_liquid.values(), default=0.0)
    ros_event = any(v >= ROS_EVENT_RAIN_MM_DAY for v in day_ros_rain.values())

    return SnowmeltResult(
        hours_used=hours_used,
        max_swe_mm=max_swe_mm,
        total_melt_mm=total_melt_mm,
        peak_daily_melt_mm=peak_daily_melt,
        peak_daily_liquid_input_mm=peak_daily_liquid,
        rain_on_snow_event=ros_event,
        rain_on_snow_score=_score(peak_daily_liquid, ros_event),
    )


def _score(peak_daily_liquid_mm: float, ros_event: bool) -> float:
    """Heuristic 0-100 summary of the snowmelt/ROS liquid-water forcing. Peak
    daily rain+melt scaled against `LIQUID_INPUT_REF_MM_DAY` and saturated at
    100; a flagged ROS event floors the score at 50 so a genuine rain-on-snow
    condition never reads as low-hazard even at modest daily totals. Display
    only -- the calibrated weight comes later from the training pipeline."""
    base = 100.0 * min(peak_daily_liquid_mm / LIQUID_INPUT_REF_MM_DAY, 1.0)
    if ros_event:
        base = max(base, 50.0)
    return base
