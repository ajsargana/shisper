#!/usr/bin/env python
"""Price the alarm load in DAYS/YEAR against 21 years of real corridor history,
and pick an operating point.

Every trigger validation before this one priced false alarms against road-matched
pseudo-absences -- points that were never confirmed non-events. That is a ratio,
not an alarm load, and it is exactly the base-rate mistake that made a cutoff of
30 look reasonable when it in fact fires on 104/104 segments and 93% of
segment-days.

This uses `corridor_daily_trigger_history.csv.gz`: 104 segments x 7512 days
(2006-01-01..2026-07-26) of real Open-Meteo/ERA5 daily weather, already carrying
`rain7d_pct_of_own_history` -- each day's 7-day rainfall expressed as a
percentile of THAT SEGMENT's own 21-year record. That per-segment relativisation
is the fix for the terrain floor: an absolute score cannot separate segments
whose static baseline already sits at ~30, but "unusual for this specific
segment" can.

Measured here, for each candidate operating point:
  recall        of the 14 real corridor events (event caught if its segment is
                alarmed on the event date or the 2 days before -- a landslide
                reported on day D is triggered by rain up to D)
  corridor-days the share of days on which ANY segment is alarmed (what the
                NDMA duty officer actually experiences)
  segment-days  alarm-days per segment per year (what a road crew experiences)
  lead time     how far ahead of the event the alarm actually raised

Stability rules are measured, not assumed: persistence (N consecutive days above
the line) and a minimum dwell time, because an alarm that flips on and off daily
is unusable regardless of its recall.
"""

import csv
import gzip
import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

HIST = Path(__file__).resolve().parent / "landslide_training" / "output" / "corridor_history"
CSV = HIST / "corridor_daily_trigger_history.csv.gz"
EVENTS = HIST / "relative_trigger_validation.json"
REPORT = HIST / "operating_point_decision.json"

# a slide reported on day D was triggered by rain on D, D-1 or D-2
EVENT_WINDOW_DAYS = 2


def load():
    series = defaultdict(dict)  # segment -> date -> pct
    with gzip.open(CSV, "rt") as f:
        for row in csv.DictReader(f):
            v = row["rain7d_pct_of_own_history"]
            if v:
                series[row["segment_code"]][date.fromisoformat(row["date"])] = float(v)
    events = json.loads(EVENTS.read_text())["events"]
    return series, events


def alarmed_days(pcts, threshold, persistence):
    """Days on which this segment is alarmed: `persistence` consecutive days at
    or above `threshold`. Returns the set of alarmed dates."""
    days = sorted(pcts)
    out, run = set(), 0
    for d in days:
        run = run + 1 if pcts[d] >= threshold else 0
        if run >= persistence:
            out.add(d)
    return out


def apply_dwell(days, dwell):
    """Once raised, an alarm stays up for `dwell` days. Prevents the on/off
    flapping that makes an alarm untrustworthy, at the cost of more alarm-days."""
    if dwell <= 1:
        return days
    out = set()
    for d in days:
        for k in range(dwell):
            out.add(d + timedelta(days=k))
    return out


def main() -> None:
    series, events = load()
    segs = sorted(series)
    all_days = sorted({d for s in segs for d in series[s]})
    n_years = (all_days[-1] - all_days[0]).days / 365.25
    print(f"segments {len(segs)}   days {len(all_days)}   span {all_days[0]}..{all_days[-1]} "
          f"({n_years:.1f} years)")

    ev_segs = {e["segment"] for e in events}
    print(f"events {len(events)} on {len(ev_segs)} distinct segments "
          f"({len(ev_segs)}/{len(segs)} = {len(ev_segs)/len(segs):.0%} of the corridor)\n")

    rows = []
    print(f"{'threshold':>9} {'persist':>8} {'dwell':>6} | {'recall':>12} "
          f"{'corridor days/yr':>17} {'seg alarm-days/yr':>18} {'med lead':>9}")
    print("-" * 92)
    for threshold in (90, 95, 97, 99, 99.5):
        for persistence, dwell in ((1, 1), (2, 1), (2, 3), (3, 3)):
            alarms = {s: apply_dwell(alarmed_days(series[s], threshold, persistence), dwell)
                      for s in segs}

            caught, leads = 0, []
            for e in events:
                s, ed = e["segment"], date.fromisoformat(e["date"])
                if s not in alarms:
                    continue
                hit = [k for k in range(EVENT_WINDOW_DAYS + 1)
                       if (ed - timedelta(days=k)) in alarms[s]]
                if hit:
                    caught += 1
                    leads.append(max(hit))

            corridor_days = len({d for s in segs for d in alarms[s]})
            seg_alarm_days = sum(len(a) for a in alarms.values())
            recall = caught / len(events)
            med_lead = sorted(leads)[len(leads) // 2] if leads else None
            rows.append(dict(threshold=threshold, persistence=persistence, dwell=dwell,
                             caught=caught, n_events=len(events), recall=round(recall, 3),
                             corridor_days_per_year=round(corridor_days / n_years, 1),
                             segment_alarm_days_per_year=round(seg_alarm_days / len(segs) / n_years, 1),
                             median_lead_days=med_lead))
            print(f"{threshold:>9} {persistence:>8} {dwell:>6} | {caught:>3}/{len(events)} "
                  f"{recall:>6.1%} {corridor_days/n_years:>17.1f} "
                  f"{seg_alarm_days/len(segs)/n_years:>18.1f} "
                  f"{(str(med_lead)+'d' if med_lead is not None else '-'):>9}")

    # What susceptibility gating buys: all events sit on a small subset of
    # segments, so restricting alarms to that subset cuts the load directly.
    print(f"\n=== how concentrated are the events? ===")
    per_seg = defaultdict(int)
    for e in events:
        per_seg[e["segment"]] += 1
    for s, c in sorted(per_seg.items(), key=lambda kv: -kv[1]):
        print(f"   {s}  {c} event(s)")

    REPORT.write_text(json.dumps(dict(
        span=[str(all_days[0]), str(all_days[-1])], years=round(n_years, 2),
        n_segments=len(segs), n_events=len(events),
        event_segments=sorted(ev_segs), events_per_segment=dict(per_seg),
        grid=rows,
        caveats=[
            "recall is over 14 corridor events only -- small sample, wide CI",
            "rain7d_pct_of_own_history is per-segment relative, so it cannot be "
            "compared across segments as an absolute severity",
            "alarm-days/year is a real operational load, unlike the pseudo-absence "
            "firing rate used in every earlier validation",
        ]), indent=2))
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
