#!/usr/bin/env python
"""Re-validate the adopted operating point on EVERY dated positive that has real
daily history -- not just the 14 corridor events.

Why the first pass was only 14: the operating point is a *relative* trigger, so
it needs each location's own multi-year rainfall record to say what "unusual
here" means, plus that record to count alarm-days/year. Only the 104 corridor
segments had that (`corridor_daily_trigger_history.csv.gz`), and only 14 real
events fall on a corridor segment. The AUC numbers were never limited this way
-- those used 172 calibration rows / 286 InSAR points -- but the alarm-load
measurement genuinely was.

The regional backfill stopped early on an Open-Meteo quota, but it did complete
15 grid cells x 7512 days, and 29 further dated positives (17 COOLR calibration
positives + 12 landslides2023) fall inside those cells. So the alarm-load test
can run on 43 dated positives today, no fetching, using only what is on disk.

Percentiles are recomputed from `rain_7d` for corridor and regional alike so the
two sources are treated identically, and always against that location's OWN
21-year record.
"""

import csv
import gzip
import json
from bisect import bisect_left
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parent / "landslide_training" / "output"
CORR = OUT / "corridor_history"
REG = OUT / "regional_history"
REPORT = OUT / "operating_point_wide_validation.json"

EVENT_WINDOW_DAYS = 2
# the adopted grades, from decide_operating_point.py
GRADES = (("WATCH", 90, 2, 3), ("ALERT", 97, 1, 1))


def series_from(path, keyfn):
    """location -> {date: rain_7d}, skipping the leading days with no 7d sum."""
    s = defaultdict(dict)
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            v = r.get("rain_7d")
            if v:
                s[keyfn(r)][date.fromisoformat(r["date"])] = float(v)
    return s


def pct_series(vals):
    """Each day's rain_7d as a percentile of that location's own record."""
    ordered = sorted(vals.values())
    n = len(ordered)
    return {d: 100.0 * bisect_left(ordered, v) / n for d, v in vals.items()}


def alarm_days(pcts, threshold, persistence, dwell):
    days = sorted(pcts)
    raised, run = set(), 0
    for d in days:
        run = run + 1 if pcts[d] >= threshold else 0
        if run >= persistence:
            raised.add(d)
    if dwell > 1:
        raised = {d + timedelta(days=k) for d in raised for k in range(dwell)}
    return raised


def main() -> None:
    corr = series_from(CORR / "corridor_daily_trigger_history.csv.gz",
                       lambda r: ("corridor", r["segment_code"]))
    reg = series_from(REG / "regional_daily_history.csv.gz",
                      lambda r: ("regional", f"{float(r['grid_lat']):.1f},{float(r['grid_lon']):.1f}"))
    raw = {**corr, **reg}
    pcts = {k: pct_series(v) for k, v in raw.items() if len(v) > 3000}
    print(f"locations with a usable record: {sum(1 for k in pcts if k[0]=='corridor')} corridor segments "
          f"+ {sum(1 for k in pcts if k[0]=='regional')} regional cells")

    # ---- assemble every dated positive that has a record ----
    targets = []  # (cohort, key, event_date)
    for e in json.loads((CORR / "relative_trigger_validation.json").read_text())["events"]:
        k = ("corridor", e["segment"])
        if k in pcts:
            targets.append(("corridor_event", k, date.fromisoformat(e["date"])))
    for p in json.loads((REG / "regional_points.json").read_text()):
        if p["label"] != 1 or not p.get("date") or p["source"] == "corridor_event":
            continue
        k = ("regional", f"{p['grid_lat']:.1f},{p['grid_lon']:.1f}")
        if k in pcts:
            targets.append((p["source"], k, date.fromisoformat(p["date"])))

    cohorts = defaultdict(list)
    for c, k, d in targets:
        cohorts[c].append((k, d))
    print("dated positives with a usable record:")
    for c, v in sorted(cohorts.items()):
        print(f"   {c:<16} {len(v)}")
    print(f"   {'TOTAL':<16} {len(targets)}\n")

    n_years = 20.5
    results = {}
    for name, threshold, persistence, dwell in GRADES:
        alarms = {k: alarm_days(v, threshold, persistence, dwell) for k, v in pcts.items()}
        print(f"=== {name}  (p{threshold}, persistence {persistence}, dwell {dwell}) ===")
        print(f"{'cohort':<18} {'caught':>10} {'recall':>9}")
        per_cohort = {}
        for c, v in sorted(cohorts.items()):
            hit = sum(1 for k, d in v
                      if any((d - timedelta(days=j)) in alarms[k] for j in range(EVENT_WINDOW_DAYS + 1)))
            per_cohort[c] = dict(caught=hit, n=len(v), recall=round(hit / len(v), 3))
            print(f"{c:<18} {hit:>4}/{len(v):<5} {hit/len(v):>8.1%}")
        tot = sum(x["caught"] for x in per_cohort.values())
        n = sum(x["n"] for x in per_cohort.values())
        print(f"{'POOLED':<18} {tot:>4}/{n:<5} {tot/n:>8.1%}")

        load = [len(alarms[k]) / n_years for k in pcts]
        load.sort()
        print(f"alarm-days/yr per location: median {load[len(load)//2]:.1f}  "
              f"p90 {load[int(len(load)*0.9)]:.1f}  max {load[-1]:.1f}\n")
        results[name] = dict(threshold=threshold, persistence=persistence, dwell=dwell,
                             per_cohort=per_cohort, pooled_caught=tot, pooled_n=n,
                             pooled_recall=round(tot / n, 3),
                             median_alarm_days_per_year=round(load[len(load) // 2], 1))

    REPORT.write_text(json.dumps(dict(
        n_locations=len(pcts), targets=len(targets), grades=results,
        caveats=[
            "regional backfill covers 15 of ~142 cells (Open-Meteo quota), so 29 of "
            "the 112 non-corridor dated positives are testable; the rest need the "
            "backfill finished, not new modelling",
            "regional cells are ~11 km ERA5 grid, coarser than a corridor segment, "
            "so regional recall is a slightly optimistic proxy for point behaviour",
        ]), indent=2))
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
