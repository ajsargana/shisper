#!/usr/bin/env python
"""Validate a COMBINED trigger on the full regional event set.

Why combined: on the 14 corridor events, half the slides happened on ordinary-rain
days (percentiles 45-79), and 10 of 14 occurred Jan-Apr rather than in the
monsoon. A rain-only trigger structurally cannot see those. This tests rainfall
anomaly OR freeze-thaw cycling OR rain-on-snow melt, each measured against the
site's OWN 21-year climatology.

Evidence base (all dated, from regional_points.json):
  * 86 real COOLR positives + 86 road-matched negatives (calibration set)
  * 26 landslides2023 slides
  * 14 corridor-linked events
Positives give recall. The negatives are the closest thing to a real
false-alarm estimate we have -- matched sites that did not slide -- so
precision-like numbers are quoted against them, and labelled as
pseudo-absences, never as confirmed non-events.

Stratified by `regime` (arid_south / himalaya_kkh / karakoram_north) to test
rather than assume that nearby same-lithology sites behave alike.
"""

import gzip
import json
import math
import sys
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUT = Path(__file__).resolve().parent / "landslide_training" / "output"
RD = OUT / "regional_history"
CSV = RD / "regional_daily_history.csv.gz"
PTS = RD / "regional_points.json"
REPORT = RD / "combined_trigger_validation.json"

CREDIT_WINDOW_DAYS = 3   # event_date is often a report date, not the failure date
FT_WINDOW = 7            # freeze-thaw cycles counted over the preceding week


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load():
    hist = defaultdict(dict)
    with gzip.open(CSV, "rt", encoding="utf-8") as fh:
        hdr = fh.readline().strip().split(",")
        ix = {n: i for i, n in enumerate(hdr)}
        for line in fh:
            p = line.rstrip("\n").split(",")
            key = (float(p[ix["grid_lat"]]), float(p[ix["grid_lon"]]))
            def g(n):
                v = p[ix[n]]
                return float(v) if v else None
            hist[key][p[ix["date"]]] = {
                "rain7": g("rain_7d"), "rain3": g("rain_3d"), "precip": g("precip_mm"),
                "tmin": g("tmin_c"), "tmax": g("tmax_c"), "tmean": g("tmean_c"),
                "snow": g("snowfall_cm"),
            }
    return hist


def derive(cellhist):
    """Per-cell derived daily signals + that cell's own climatological percentiles."""
    days = sorted(cellhist)
    idx = {d: i for i, d in enumerate(days)}
    ft, ros = {}, {}
    for i, d in enumerate(days):
        # freeze-thaw cycles in the trailing week: days crossing 0C
        lo = max(0, i - FT_WINDOW + 1)
        cyc = 0
        for j in range(lo, i + 1):
            r = cellhist[days[j]]
            if r["tmin"] is not None and r["tmax"] is not None and r["tmin"] < 0.0 <= r["tmax"]:
                cyc += 1
        ft[d] = cyc
        # rain-on-snow: rain falling while snowpack plausibly present and melting
        r = cellhist[d]
        s7 = sum((cellhist[days[j]]["snow"] or 0.0) for j in range(max(0, i - 13), i + 1))
        melt = (r["tmean"] or -99) > 1.0
        ros[d] = (r["precip"] or 0.0) if (s7 > 1.0 and melt) else 0.0
    def pct_table(vals):
        v = sorted(x for x in vals if x is not None)
        return v
    return {
        "days": days, "idx": idx, "ft": ft, "ros": ros,
        "rain7_sorted": pct_table(c["rain7"] for c in cellhist.values()),
        "ros_sorted": pct_table(ros.values()),
    }


def pctile_of(sorted_vals, v):
    if v is None or not sorted_vals:
        return None
    lo, hi = 0, len(sorted_vals)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_vals[mid] < v:
            lo = mid + 1
        else:
            hi = mid
    return 100.0 * lo / len(sorted_vals)


def main() -> None:
    pts = json.loads(PTS.read_text(encoding="utf-8"))
    hist = load()
    der = {k: derive(v) for k, v in hist.items()}
    print(f"history: {len(hist)} cells; points: {len(pts)}")

    dated = [p for p in pts if p.get("date")]
    # thresholds are per-cell percentiles; rules are evaluated in the credit window
    def fired(p, rain_q, ft_min, ros_q):
        key = (p["grid_lat"], p["grid_lon"])
        ch, dv = hist.get(key), der.get(key)
        if not ch or not dv:
            return None
        y, m, dd = (int(x) for x in p["date"][:10].split("-"))
        base = date(y, m, dd)
        rthr = dv["rain7_sorted"][min(len(dv["rain7_sorted"]) - 1,
                                      int(len(dv["rain7_sorted"]) * rain_q / 100.0))]
        rosnz = [x for x in dv["ros_sorted"] if x > 0]
        rosthr = (rosnz[min(len(rosnz) - 1, int(len(rosnz) * ros_q / 100.0))] if rosnz else float("inf"))
        for back in range(CREDIT_WINDOW_DAYS + 1):
            k = (base - timedelta(days=back)).isoformat()
            if k not in ch:
                continue
            if (ch[k]["rain7"] or 0) >= rthr:
                return "rain"
            if dv["ft"].get(k, 0) >= ft_min:
                return "freeze_thaw"
            if dv["ros"].get(k, 0) >= rosthr:
                return "rain_on_snow"
        return None

    CONFIGS = [
        ("rain p90 only",              90, 99, 101),
        ("rain p90 + FT>=3",           90, 3, 101),
        ("rain p90 + FT>=3 + RoS p75", 90, 3, 75),
        ("rain p85 + FT>=2 + RoS p60", 85, 2, 60),
        ("rain p95 + FT>=4 + RoS p90", 95, 4, 90),
    ]

    pos = [p for p in dated if p["label"] == 1]
    neg = [p for p in dated if p["label"] == 0]
    print(f"positives={len(pos)} negatives={len(neg)}\n")

    print("=== combined trigger: recall on real slides vs firing rate on matched pseudo-absences ===")
    print(f"{'config':<30} {'recall':>16} {'95% CI':>15} {'neg fire':>12} {'lift':>6}")
    print("-" * 84)
    results = []
    for label, rq, ftm, rosq in CONFIGS:
        hp = [fired(p, rq, ftm, rosq) for p in pos]
        hn = [fired(p, rq, ftm, rosq) for p in neg]
        k = sum(1 for x in hp if x)
        kn = sum(1 for x in hn if x)
        rec = k / len(pos)
        nfr = kn / len(neg) if neg else 0
        lo, hi = wilson(k, len(pos))
        results.append(dict(config=label, rain_pctile=rq, ft_min=ftm, ros_pctile=rosq,
                            recall=round(rec, 3), ci95=[round(lo, 3), round(hi, 3)],
                            caught=k, n_pos=len(pos),
                            neg_fire_rate=round(nfr, 3), neg_fired=kn, n_neg=len(neg),
                            lift=round(rec / nfr, 2) if nfr else None,
                            by_rule={r: sum(1 for x in hp if x == r)
                                     for r in ("rain", "freeze_thaw", "rain_on_snow")}))
        print(f"{label:<30} {k:>3}/{len(pos):<3} {rec:>7.1%} [{lo:>5.1%},{hi:>5.1%}] "
              f"{kn:>4}/{len(neg):<3} {nfr:>4.1%} {rec/nfr if nfr else 0:>5.2f}x")

    best = results[2]
    print(f"\n=== which rule caught what, for '{best['config']}' ===")
    for r, c in best["by_rule"].items():
        print(f"   {r:<14} {c:>3} / {best['n_pos']}")

    print("\n=== stratified by regime (config: rain p90 + FT>=3 + RoS p75) ===")
    print(f"{'regime':<18} {'n_pos':>6} {'recall':>8} {'n_neg':>6} {'neg fire':>9}")
    print("-" * 52)
    strat = {}
    for reg in ("himalaya_kkh", "karakoram_north", "arid_south"):
        rp = [p for p in pos if p["regime"] == reg]
        rn = [p for p in neg if p["regime"] == reg]
        if not rp:
            continue
        k = sum(1 for p in rp if fired(p, 90, 3, 75))
        kn = sum(1 for p in rn if fired(p, 90, 3, 75))
        strat[reg] = dict(n_pos=len(rp), recall=round(k / len(rp), 3), caught=k,
                          n_neg=len(rn), neg_fire=round(kn / len(rn), 3) if rn else None)
        print(f"{reg:<18} {len(rp):>6} {k/len(rp):>7.1%} {len(rn):>6} "
              f"{(kn/len(rn) if rn else 0):>8.1%}")

    print("\n=== event-day percentiles by source (is the signal there at all?) ===")
    for src in ("corridor_event", "calib_pos", "slides2023", "calib_neg"):
        ss = [p for p in dated if p["source"] == src]
        vals = []
        for p in ss:
            key = (p["grid_lat"], p["grid_lon"])
            if key not in hist:
                continue
            v = hist[key].get(p["date"][:10], {}).get("rain7")
            q = pctile_of(der[key]["rain7_sorted"], v)
            if q is not None:
                vals.append(q)
        if vals:
            vals.sort()
            print(f"   {src:<16} n={len(vals):>3}  median rain7d pctile={vals[len(vals)//2]:>5.1f}%  "
                  f"share >p90: {sum(1 for v in vals if v>=90)/len(vals):>5.1%}")

    REPORT.write_text(json.dumps(dict(results=results, stratified=strat,
                                      credit_window_days=CREDIT_WINDOW_DAYS,
                                      caveats=[
                                          "negatives are road-matched pseudo-absences, NOT confirmed non-events",
                                          "weather is per ~11km reanalysis cell; nearby points share a cell",
                                          "event dates may be report dates; hence the credit window",
                                      ]), indent=2))
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
