"""The adopted trigger layer: is this segment's rainfall unusual FOR THIS SEGMENT?

Absolute hazard cutoffs cannot alarm on this corridor. The static terrain
component alone puts every segment near 30, so a cutoff anywhere in the 30-35
band fires on 104/104 segments across 93% of segment-days -- measured, not
assumed. Raising the cutoff instead flaps: 94/104 segments cross 35 but only
10/104 cross 50, so a couple of millimetres of rain swings the whole corridor.

What does separate a firing day from an ordinary one is *rainfall relative to
that segment's own history*, because 83% of the score's variance is within a
segment over time rather than between segments. So each segment carries its own
`rain_7d` cut values, precomputed as percentiles of its own 21-year daily record
(`scripts/build_segment_trigger_cuts.py`), and the live check is a comparison
against those. Storing the cuts rather than the history means no time series has
to be loaded at request time.

Grades and their measured cost, from `scripts/decide_operating_point.py` and
`scripts/validate_operating_point_wide.py`:

    WATCH  p90, 2 consecutive cycles to arm, 3-day dwell
           48.8% recall pooled over 43 dated positives, ~42 alarm-days/yr
    ALERT  p97, arms immediately, no dwell
           30.2% recall pooled, ~11 alarm-days/yr

Both numbers are honest ceilings, not targets: on the strictly held-out
landslides2023 set the same rules catch 25.0% and 8.3%. Roughly half of real
events simply do not occur on rainfall-anomalous days, so no threshold on this
signal reaches high recall -- pushing to p99 drops recall to 0-14%. That is a
property of the evidence, not of the rule.

The stability rules exist because an alarm that toggles daily is worse than no
alarm. `persistence` requires N consecutive qualifying cycles before arming
(suppresses single-sample spikes) and `dwell` holds the grade up for N days
after it last qualified (suppresses the drop-out mid-storm). They are measured
in the operating curve above, not bolted on afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

# (grade, percentile, cycles required to arm, days held once raised)
GRADE_RULES = (
    ("ALERT", 97.0, 1, 1),
    ("WATCH", 90.0, 2, 3),
)

NO_TRIGGER = "NONE"


@dataclass(frozen=True)
class TriggerResult:
    grade: str
    rain7d_pct: float | None
    reason: str


def _percentile_of(rain_7d_mm: float, cuts: dict[str, float]) -> float | None:
    """Interpolate the segment's own percentile from its stored cut values.

    `cuts` maps a percentile (as a string, e.g. "90") to that segment's rain_7d
    in mm at that percentile. Only a handful of cuts are stored, so this reports
    the highest cut the value clears -- deliberately coarse, and never
    extrapolated beyond the stored range, because the grade only ever depends on
    whether a specific cut is cleared.
    """
    if not cuts:
        return None
    ordered = sorted(((float(p), v) for p, v in cuts.items()), key=lambda kv: kv[0])
    best = 0.0
    for pct, cut in ordered:
        if rain_7d_mm >= cut:
            best = pct
    return best


def evaluate(
    rain_7d_mm: float | None,
    cuts: dict[str, float] | None,
    recent_qualifying: dict[str, list[datetime]],
    now: datetime,
) -> TriggerResult:
    """Grade one segment.

    `recent_qualifying[grade]` is the timestamps at which this segment has
    already cleared that grade's percentile, most recent first, drawn from the
    stored assessment history -- the persistence and dwell rules need real past
    cycles, and inventing them would fabricate an alarm.
    """
    if rain_7d_mm is None or not cuts:
        # A real absence, not a quiet "no alarm": without rainfall or without a
        # climatology for this segment there is no basis to say anything is
        # unusual here, and saying NONE would read as an all-clear.
        return TriggerResult(NO_TRIGGER, None, "no rainfall reading or no segment climatology")

    pct = _percentile_of(rain_7d_mm, cuts)
    arming: list[str] = []

    for grade, threshold, persistence, dwell in GRADE_RULES:
        cut = cuts.get(str(int(threshold)))
        if cut is None:
            continue
        qualifies_now = rain_7d_mm >= cut
        prior = [t for t in recent_qualifying.get(grade, []) if t <= now]

        if qualifies_now:
            if persistence <= 1:
                return TriggerResult(grade, pct, f"rain_7d {rain_7d_mm:.1f}mm >= p{threshold:.0f} cut {cut:.1f}mm")
            # need `persistence` consecutive cycles including this one
            window = now - timedelta(days=persistence)
            seen = sum(1 for t in prior if t >= window)
            if seen >= persistence - 1:
                return TriggerResult(
                    grade, pct,
                    f"rain_7d {rain_7d_mm:.1f}mm >= p{threshold:.0f} cut {cut:.1f}mm "
                    f"for {persistence} consecutive cycles",
                )
            # Qualifying but not yet persistent. This is the single most
            # misleading state to report as a bare "no alarm", so it is carried
            # out to the reason rather than falling through to the "below cut"
            # message, which would be flatly untrue.
            arming.append(
                f"{grade} arming: rain_7d {rain_7d_mm:.1f}mm clears its p{threshold:.0f} "
                f"cut {cut:.1f}mm but has {seen + 1}/{persistence} consecutive cycles"
            )
            continue

        # not qualifying now -- but hold the grade up through its dwell window
        if dwell > 1 and prior:
            if now - prior[0] < timedelta(days=dwell):
                return TriggerResult(
                    grade, pct,
                    f"holding {grade} through its {dwell}-day dwell "
                    f"(last qualified {(now - prior[0]).days}d ago)",
                )

    if arming:
        return TriggerResult(NO_TRIGGER, pct, "; ".join(arming))
    return TriggerResult(NO_TRIGGER, pct, f"rain_7d {rain_7d_mm:.1f}mm below this segment's p90 cut")
