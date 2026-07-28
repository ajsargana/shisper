#!/usr/bin/env python
"""Validate the combined trigger using ONLY data already extracted per point.

No API calls. The per-point training rows already carry every trigger factor at
each event's own date and location, including `monthly_rainfall_anomaly`, which
is *already* rainfall measured against that site's own climatology -- the exact
"unusual for this place" signal a long history backfill would have recomputed.

Evidence:
  positives  86 real COOLR slides (calibration) + 26 landslides2023 slides
  negatives  86 road-matched pseudo-absences (the only false-alarm pricing that
             exists; NOT confirmed non-events)

Each rule's threshold is set as a percentile of the NEGATIVE distribution, i.e.
"what is normal at a comparable site that did not fail". Recall is then measured
on positives and the firing rate on negatives, so both numbers come from the
same definition of normal.

Stratified by regime so nearby same-lithology sites are tested for similar
behaviour rather than assumed to have it.
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

OUT = Path(__file__).resolve().parent / "landslide_training" / "output"
CALIB = OUT / "kkh172_hma_rows_rain_on_snow.json"
SLIDES = OUT / "slides2023_hma_rows_rain_on_snow.json"
REPORT = OUT / "trigger_validation_from_rows.json"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def regime(lat):
    if lat < 32.0:
        return "arid_south"
    if lat >= 35.5:
        return "karakoram_north"
    return "himalaya_kkh"


def pct(vals, q):
    v = sorted(x for x in vals if x is not None)
    if not v:
        return None
    return v[min(len(v) - 1, int(len(v) * q / 100.0))]


def main() -> None:
    calib = json.loads(CALIB.read_text(encoding="utf-8"))
    slides = json.loads(SLIDES.read_text(encoding="utf-8"))
    for r in calib:
        r["_src"] = "calib"
    for r in slides:
        r["_src"] = "slides2023"
        r["label"] = 1
    for r in calib + slides:
        r["_regime"] = regime(r["lat"])

    pos_c = [r for r in calib if r["label"] == 1]
    neg = [r for r in calib if r["label"] == 0]
    pos_all = pos_c + slides
    print(f"positives: {len(pos_c)} calib + {len(slides)} slides2023 = {len(pos_all)}")
    print(f"negatives: {len(neg)} road-matched pseudo-absences\n")

    # thresholds calibrated on NEGATIVES = "normal for a comparable site"
    def thresholds(q_rain, q_ros, q_thaw, q_sm):
        return {
            "rain_anomaly": pct([r.get("monthly_rainfall_anomaly") for r in neg], q_rain),
            "rain_on_snow": pct([r.get("rain_on_snow_score") for r in neg], q_ros),
            # thaw depth is INVERTED: positives have SHALLOWER thaw (median 1.23m
            # vs 1.87m) -- a frozen plane close to the surface is the failure
            # plane, so the rule fires BELOW the threshold
            "thaw_shallow": pct([r.get("freeze_thaw_frequency") for r in neg], 100 - q_thaw),
            "soil_moisture": pct([r.get("soil_moisture") for r in neg], q_sm),
        }

    def fired(r, t, rules):
        hits = []
        if "rain" in rules:
            v = r.get("monthly_rainfall_anomaly")
            if v is not None and t["rain_anomaly"] is not None and v >= t["rain_anomaly"]:
                hits.append("rain")
        if "ros" in rules:
            v = r.get("rain_on_snow_score")
            if v is not None and t["rain_on_snow"] is not None and v >= t["rain_on_snow"]:
                hits.append("rain_on_snow")
        if "thaw" in rules:
            v = r.get("freeze_thaw_frequency")
            if v is not None and t["thaw_shallow"] is not None and v <= t["thaw_shallow"]:
                hits.append("thaw_shallow")
        if "sm" in rules:
            v = r.get("soil_moisture")
            if v is not None and t["soil_moisture"] is not None and v >= t["soil_moisture"]:
                hits.append("soil_moisture")
        return hits

    CONFIGS = [
        ("rain only            @neg p90", (90, 101, 0, 101), ("rain",)),
        ("rain+RoS             @neg p90", (90, 90, 0, 101), ("rain", "ros")),
        ("rain+RoS+thaw        @neg p90", (90, 90, 90, 101), ("rain", "ros", "thaw")),
        ("rain+RoS+thaw+SM     @neg p90", (90, 90, 90, 90), ("rain", "ros", "thaw", "sm")),
        ("rain+RoS+thaw        @neg p75", (75, 75, 75, 101), ("rain", "ros", "thaw")),
        ("rain+RoS+thaw        @neg p95", (95, 95, 95, 101), ("rain", "ros", "thaw")),
    ]

    print("=== recall on real slides vs firing rate on matched pseudo-absences ===")
    print(f"{'config':<32} {'recall(all pos)':>18} {'95% CI':>15} {'neg fire':>12} {'lift':>6}")
    print("-" * 90)
    results = []
    for label, qs, rules in CONFIGS:
        t = thresholds(*qs)
        hp = [fired(r, t, rules) for r in pos_all]
        hn = [fired(r, t, rules) for r in neg]
        k = sum(1 for h in hp if h)
        kn = sum(1 for h in hn if h)
        rec = k / len(pos_all)
        nfr = kn / len(neg)
        lo, hi = wilson(k, len(pos_all))
        by_rule = {}
        for h in hp:
            for r_ in h:
                by_rule[r_] = by_rule.get(r_, 0) + 1
        # unique contribution: positives caught ONLY by this rule
        only = {}
        for r_ in ("rain", "rain_on_snow", "thaw_shallow", "soil_moisture"):
            only[r_] = sum(1 for h in hp if h == [r_])
        results.append(dict(config=label, recall=round(rec, 3), ci95=[round(lo, 3), round(hi, 3)],
                            caught=k, n_pos=len(pos_all), neg_fired=kn, n_neg=len(neg),
                            neg_fire_rate=round(nfr, 3), lift=round(rec / nfr, 2) if nfr else None,
                            by_rule=by_rule, caught_only_by=only))
        print(f"{label:<32} {k:>4}/{len(pos_all):<4} {rec:>6.1%} [{lo:>5.1%},{hi:>5.1%}] "
              f"{kn:>3}/{len(neg):<3} {nfr:>5.1%} {(rec/nfr if nfr else 0):>5.2f}x")

    best = results[2]
    print(f"\n=== rule contribution for '{best['config']}' ===")
    print(f"   {'rule':<16} {'fired on pos':>13} {'sole catcher':>14}")
    for r_ in ("rain", "rain_on_snow", "thaw_shallow"):
        print(f"   {r_:<16} {best['by_rule'].get(r_,0):>13} {best['caught_only_by'].get(r_,0):>14}")

    print("\n=== stratified by regime (rain+RoS+thaw @neg p90) ===")
    t = thresholds(90, 90, 90, 101)
    rules = ("rain", "ros", "thaw")
    print(f"{'regime':<18} {'n_pos':>6} {'recall':>9} {'n_neg':>6} {'neg fire':>10}")
    print("-" * 54)
    strat = {}
    for reg in ("himalaya_kkh", "karakoram_north", "arid_south"):
        rp = [r for r in pos_all if r["_regime"] == reg]
        rn = [r for r in neg if r["_regime"] == reg]
        if not rp:
            continue
        k = sum(1 for r in rp if fired(r, t, rules))
        kn = sum(1 for r in rn if fired(r, t, rules))
        strat[reg] = dict(n_pos=len(rp), caught=k, recall=round(k / len(rp), 3),
                          n_neg=len(rn), neg_fire=round(kn / len(rn), 3) if rn else None)
        print(f"{reg:<18} {len(rp):>6} {k/len(rp):>8.1%} {len(rn):>6} "
              f"{(kn/len(rn) if rn else float('nan')):>9.1%}")

    print("\n=== held-out check: thresholds from calib negatives, recall on slides2023 only ===")
    k = sum(1 for r in slides if fired(r, t, rules))
    lo, hi = wilson(k, len(slides))
    print(f"   slides2023 (never used to set thresholds): {k}/{len(slides)} = {k/len(slides):.1%} "
          f"[{lo:.1%},{hi:.1%}]")

    REPORT.write_text(json.dumps(dict(
        results=results, stratified=strat,
        holdout_slides2023=dict(caught=k, n=len(slides), recall=round(k / len(slides), 3)),
        caveats=[
            "negatives are road-matched pseudo-absences, NOT confirmed non-events -- "
            "firing rate on them is an upper-bound proxy for false alarms, not a measured FP rate",
            "monthly_rainfall_anomaly is already climatology-relative per site",
            "thaw rule is inverted (fires on SHALLOW thaw depth)",
            "no operational alarm-load (days/year) here -- that needs the time-series backfill",
        ]), indent=2))
    print(f"\nwrote {REPORT}")


if __name__ == "__main__":
    main()
