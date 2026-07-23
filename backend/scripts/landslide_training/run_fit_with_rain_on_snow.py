#!/usr/bin/env python
"""Runs fit_model.run_training on the rain-on-snow-augmented rows to produce
the L2 (main-model) calibrated weight for `rain_on_snow_score` and the
re-fitted weight vector for the full factor set.

Standalone: rows come from the augmented file, thresholds from the transcribed
corridor dictionary (feature_combination_search_v4.THRESHOLDS). The current
baseline is kkh172patch4's *proposed* weights -- those are what went live when
patch4 was applied (patch4's own `current_weights` is the pre-patch4 state, so
using it makes the deltas look like a huge spurious reset, e.g. toe_erosion
0->0.18 when it is actually already 0.20 live). rain_on_snow_score is seeded at
0.0 (not deployed yet), so the whole 1.2 budget just redistributes. Excludes
road_proximity_km from the fit, same as the canonical runs."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.landslide_training.feature_combination_search_v4 import THRESHOLDS
from scripts.landslide_training.fit_model import FACTOR_NAMES, run_training

ROWS = Path(__file__).parent / "output" / "kkh172patch2_rows_slope_stability_toe_erosion_soilmoisture_rain_on_snow.json"
CURRENT = Path(__file__).parent / "output" / "kkh172patch4.json"
EXCLUDE = ("road_proximity_km",)


def main() -> None:
    rows = json.loads(ROWS.read_text(encoding="utf-8"))
    # patch4's *proposed* is the live baseline (see module docstring), not its
    # `current_weights`.
    current_weights = dict(json.loads(CURRENT.read_text(encoding="utf-8"))["proposed_weights"])
    current_weights.setdefault("rain_on_snow_score", 0.0)  # new factor, not yet deployed

    result = run_training(rows, THRESHOLDS, current_weights, cv_folds=5, exclude_factors=EXCLUDE)

    print(f"n={result.n_samples} (pos {result.n_positives} / neg {result.n_negatives}); "
          f"folds={len(result.fold_metrics)}")
    print(f"mean CV AUC = {result.mean_auc:.4f} (std {result.std_auc:.4f})   mean recall = {result.mean_recall:.4f}")
    print("(canonical kkh172patch4 L2 baseline: AUC 0.9207, recall 0.7525)\n")

    print(f"{'factor':30s} {'current':>9} {'proposed':>9} {'delta':>8} {'avail%':>7}")
    print("-" * 68)
    for name in sorted(FACTOR_NAMES, key=lambda n: -result.proposed_weights.get(n, 0.0)):
        cur = result.current_weights.get(name, 0.0)
        prop = result.proposed_weights.get(name, 0.0)
        avail = result.availability_pct.get(name, 0.0)
        mark = "  <-- NEW" if name == "rain_on_snow_score" else ("  (excluded)" if name in EXCLUDE else "")
        print(f"{name:30s} {cur:9.4f} {prop:9.4f} {prop-cur:+8.4f} {avail:7.1f}{mark}")

    print(f"\nsum current = {sum(result.current_weights.values()):.4f}   "
          f"sum proposed = {sum(result.proposed_weights.values()):.4f}")
    ros = result.proposed_weights.get("rain_on_snow_score", 0.0)
    print(f"\n>>> rain_on_snow_score calibrated (L2) weight = {ros:.4f}  "
          f"(rank {sorted(result.proposed_weights.values(), reverse=True).index(ros)+1} of {len(result.proposed_weights)})")


if __name__ == "__main__":
    main()
