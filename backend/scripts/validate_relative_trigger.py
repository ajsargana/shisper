#!/usr/bin/env python
"""First real test of the two-layer design's TRIGGER half.

Question: on the 14 known corridor landslide events, was the 7-day antecedent
rainfall unusual *for that segment* -- and if we alarmed on "unusual", how often
would we alarm overall? That pair (recall, alarm load) is the only honest way to
state what a warning system delivers.

Uses the 21-year backfilled history (corridor_daily_trigger_history.csv.gz) for
both the per-segment percentile of each event day AND the base alarm rate, so
recall and false-alarm load come from the same distribution.

Reports recall with an explicit binomial confidence interval, because 14 events
cannot support a precise number and pretending otherwise is how these systems
lose credibility.
"""

import asyncio
import gzip
import json
import math
import sys
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.session import get_sessionmaker

D = Path(__file__).resolve().parent / "landslide_training" / "output" / "corridor_history"
CSV = D / "corridor_daily_trigger_history.csv.gz"
REPORT = D / "relative_trigger_validation.json"

# a slide is credited to the trigger if the trigger fired on the event day or in
# the few days before it (antecedent rain drives failure, and event dates in
# COOLR-derived inventories are frequently the REPORT date, not the failure date)
CREDIT_WINDOW_DAYS = 3
PCTLS = [80, 85, 90, 95, 97.5, 99]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


async def corridor_events() -> list[dict]:
    sm = get_sessionmaker()
    async with sm() as db:
        seg_by_aoi = {
            r.aoi_id: r.code
            for r in (
                await db.execute(
                    select(AOI.code, CorridorSegment.aoi_id)
                    .join(CorridorSegment, CorridorSegment.aoi_id == AOI.id)
                    .join(Corridor, Corridor.id == CorridorSegment.corridor_id)
                    .where(Corridor.code == "thakot_dasu_kkh")
                )
            ).all()
        }
        evs = (
            await db.execute(
                select(HistoricalLandslideEvent)
                .where(HistoricalLandslideEvent.nearest_segment_aoi_id.in_(list(seg_by_aoi)))
                .where(HistoricalLandslideEvent.event_date.isnot(None))
                .order_by(HistoricalLandslideEvent.event_date)
            )
        ).scalars().all()
    return [{"date": e.event_date.date().isoformat(),
             "segment": seg_by_aoi[e.nearest_segment_aoi_id],
             "title": (e.title or "")[:40]} for e in evs]


def load_history():
    """{segment: {date: rain_7d}} plus per-segment sorted rain_7d for percentiles."""
    hist: dict[str, dict[str, float]] = defaultdict(dict)
    with gzip.open(CSV, "rt", encoding="utf-8") as fh:
        hdr = fh.readline().strip().split(",")
        ix = {n: i for i, n in enumerate(hdr)}
        for line in fh:
            p = line.rstrip("\n").split(",")
            v = p[ix["rain_7d"]]
            if v:
                hist[p[ix["segment_code"]]][p[ix["date"]]] = float(v)
    return hist


def main() -> None:
    events = asyncio.run(corridor_events())
    hist = load_history()
    print(f"{len(events)} dated corridor events; history for {len(hist)} segments\n")

    # per-segment thresholds at each percentile
    thresholds: dict[str, dict[int, float]] = {}
    for seg, series in hist.items():
        vals = sorted(series.values())
        thresholds[seg] = {}
        for q in PCTLS:
            thresholds[seg][q] = vals[min(len(vals) - 1, int(len(vals) * q / 100.0))]

    print("=== per-event 7-day rainfall, as a percentile of that segment's own 21-year history ===")
    print(f"{'date':<12} {'segment':<26} {'rain7d':>7} {'own pctile':>11}")
    print("-" * 60)
    ev_pct = []
    for e in events:
        series = hist.get(e["segment"], {})
        v = series.get(e["date"])
        if v is None:
            print(f"{e['date']:<12} {e['segment']:<26} {'--':>7} {'no history':>11}")
            ev_pct.append(None)
            continue
        vals = sorted(series.values())
        lo, hi = 0, len(vals)
        while lo < hi:
            mid = (lo + hi) // 2
            if vals[mid] < v:
                lo = mid + 1
            else:
                hi = mid
        pct = 100.0 * lo / len(vals)
        ev_pct.append(pct)
        print(f"{e['date']:<12} {e['segment']:<26} {v:>7.1f} {pct:>10.1f}%")

    print("\n=== trigger performance: recall vs alarm load (same 21-year distribution) ===")
    print(f"{'threshold':>10} {'caught':>8} {'recall':>8} {'95% CI':>16} {'alarm days/yr/seg':>19} {'corridor-days/yr':>17}")
    print("-" * 84)
    out = []
    n_ev = len(events)
    for q in PCTLS:
        caught = 0
        for e in events:
            series = hist.get(e["segment"], {})
            thr = thresholds.get(e["segment"], {}).get(q)
            if thr is None:
                continue
            # credit if trigger was over threshold on the event day or up to
            # CREDIT_WINDOW_DAYS before
            from datetime import date as _d
            y, m, dd = (int(x) for x in e["date"].split("-"))
            base = _d(y, m, dd)
            hit = False
            for back in range(0, CREDIT_WINDOW_DAYS + 1):
                key = (base - timedelta(days=back)).isoformat()
                if key in series and series[key] >= thr:
                    hit = True
                    break
            caught += hit
        # alarm load: fraction of all segment-days over threshold
        fires = sum(1 for seg, series in hist.items()
                    for v in series.values() if v >= thresholds[seg][q])
        totdays = sum(len(s) for s in hist.values())
        rate = fires / totdays
        lo, hi = wilson(caught, n_ev)
        out.append(dict(percentile=q, caught=caught, n=n_ev, recall=round(caught / n_ev, 3),
                        ci95=[round(lo, 3), round(hi, 3)], alarm_rate=round(rate, 4),
                        alarm_days_per_year_per_segment=round(rate * 365, 1),
                        corridor_alarm_days_per_year=round(rate * 365 * len(hist), 0)))
        print(f"{'p' + str(q):>10} {caught:>4}/{n_ev:<3} {caught/n_ev:>7.1%} "
              f"  [{lo:>5.1%},{hi:>5.1%}] {rate*365:>18.1f} {rate*365*len(hist):>17.0f}")

    REPORT.write_text(json.dumps(dict(
        events=events, event_percentiles=ev_pct, credit_window_days=CREDIT_WINDOW_DAYS,
        n_segments=len(hist), results=out,
        caveats=[
            "14 events only -- recall CIs are wide; treat point estimates as indicative",
            "rainfall history is per ~11km reanalysis grid cell (11 cells for 104 segments)",
            "event_date may be a report date, not the failure date; hence the credit window",
            "alarm load is a rate over 21 years of real weather, not a validated FP rate "
            "(no confirmed non-event inventory exists)",
        ]), indent=2))
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
