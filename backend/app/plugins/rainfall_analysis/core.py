"""Pure math for rainfall cumulative windows and monthly anomaly. No network
or DB access here -- service.py supplies real observation/climatology rows,
this module only sums and compares them."""

from datetime import datetime


def cumulative_precipitation_mm(observations: list[tuple[datetime, float | None]], since: datetime) -> float:
    """Sums precipitation_mm for every observation at or after `since`.
    None values (missing hourly readings) are skipped, not treated as 0 --
    a run of missing hours should under-report rather than silently assume
    dry weather."""
    return sum(
        precip for observed_at, precip in observations
        if observed_at >= since and precip is not None
    )


def monthly_anomaly_pct(
    month_to_date_mm: float,
    baseline_mean_monthly_mm: float,
    elapsed_days: int,
    days_in_month: int,
) -> float | None:
    """Compares real month-to-date rainfall against a real climatological
    baseline, prorated to the same elapsed-day fraction of the month (so a
    partial month isn't compared against a full month's baseline). Returns
    None when there's no usable baseline to compare against -- never
    defaults to 0% (that would silently claim "normal" without evidence)."""
    if baseline_mean_monthly_mm <= 0 or days_in_month <= 0:
        return None
    baseline_prorated_mm = baseline_mean_monthly_mm * (elapsed_days / days_in_month)
    if baseline_prorated_mm <= 0:
        return None
    return 100.0 * (month_to_date_mm - baseline_prorated_mm) / baseline_prorated_mm
