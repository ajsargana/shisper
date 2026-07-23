#!/usr/bin/env python
"""Greedy forward-selection feature study across L2 logistic regression,
Random Forest, and Gradient Boosting -- answers "which factors actually
matter, and how many do we need" empirically, rather than assuming the
full factor set (minus known-confounded ones) is the right fit.

Not a literal brute-force of every combination from 5-21 factors --
C(21,5)+C(21,6)+...+C(21,21) is in the tens of millions, computationally
infeasible and not more informative than a principled search. Greedy
forward selection (start empty, repeatedly add whichever remaining factor
most improves mean CV AUC, until every candidate is added) gives the same
practical answer -- an importance ranking and a real performance-vs-size
curve -- in O(n^2) fits instead of O(2^n).

Also reports each checkpoint's *confidence distribution*, not just AUC/
recall: the fraction of predictions landing in the ambiguous 35-65 "coin
flip" band vs. confidently high/low. A model can have strong AUC (correct
relative ranking) while still hedging every individual call near 50 --
AUC alone won't surface that, and it's exactly the failure mode a real
deployed alert threshold cares about.

Run via `docker compose exec -T backend python
scripts/landslide_training/feature_selection_search.py`"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from scripts.landslide_training.fit_model import FACTOR_NAMES, build_normalized_matrix, impute_missing, spatial_block_ids

ROWS_PATH = Path(__file__).parent / "output" / "kkh172patch2_rows_slope_stability_toe_erosion_soilmoisture.json"
CYCLE_COUNT_PATH = Path("/tmp/cycle_count_test.json")
CORRIDOR_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "corridors" / "thakot_dasu_kkh.yaml"

# road_proximity_km stays excluded throughout (see DATASET_README.md --
# near-total positive/negative distributional separation traced to how the
# two classes were sampled, not a trustworthy graded hazard signal; this
# search is about which *legitimate* factors matter, not re-litigating
# that decision).
EXCLUDED = ("road_proximity_km",)
# rain_on_snow_score is a not-yet-calibrated candidate (like freeze_thaw_cycle_count):
# added here so the search can decide whether it earns a weight, but kept OUT of
# fit_model.FACTOR_NAMES so existing fits against configs that lack its threshold
# don't KeyError. It graduates into FACTOR_NAMES + the deployed config once
# calibrated. Produced by add_rain_on_snow_feature.py; 0-100, so low/high 0/100.
CANDIDATE_FACTORS = tuple(n for n in FACTOR_NAMES if n not in EXCLUDED) + (
    "freeze_thaw_cycle_count", "rain_on_snow_score",
)

MODELS = {
    "L2 Logistic": lambda: LogisticRegression(max_iter=2000),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=3, random_state=42),
    "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=42),
}

CHECKPOINT_SIZES = (5, 8, 10, 13, 16, 19, len(CANDIDATE_FACTORS))


def _load_rows() -> list[dict]:
    rows = json.loads(ROWS_PATH.read_text(encoding="utf-8"))
    cycle_by_point = {r["point_id"]: r["cycle_count"] for r in json.loads(CYCLE_COUNT_PATH.read_text(encoding="utf-8"))}
    for r in rows:
        r["freeze_thaw_cycle_count"] = cycle_by_point.get(r["point_id"])
    return rows


def _cv_score(X: np.ndarray, labels: np.ndarray, groups: np.ndarray, make_model, splits) -> dict:
    all_true, all_proba, recalls = [], [], []
    for train_idx, test_idx in splits:
        model = make_model()
        model.fit(X[train_idx], labels[train_idx])
        proba = model.predict_proba(X[test_idx])[:, 1]
        pred = model.predict(X[test_idx])
        y_true = labels[test_idx]
        all_true.extend(y_true)
        all_proba.extend(proba)
        recalls.append(recall_score(y_true, pred, zero_division=0))
    all_true_arr, all_proba_arr = np.array(all_true), np.array(all_proba) * 100
    auc = roc_auc_score(all_true_arr, all_proba_arr) if len(np.unique(all_true_arr)) > 1 else None
    ambiguous_pct = 100.0 * np.sum((all_proba_arr > 35) & (all_proba_arr < 65)) / len(all_proba_arr)
    return {"auc": auc, "recall": float(np.mean(recalls)), "ambiguous_pct": float(ambiguous_pct)}


def forward_selection(rows: list[dict], thresholds: dict, model_name: str, make_model) -> list[tuple[str, dict]]:
    groups = spatial_block_ids(np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]))
    labels = np.array([r["label"] for r in rows])
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    # Build a fixed set of splits ONCE using the full candidate set's group
    # structure -- group ids don't depend on which factors are selected, so
    # this keeps every step's fold membership identical, an apples-to-apples
    # comparison as factors are added one at a time.
    dummy_df, _, _ = build_normalized_matrix(rows, thresholds, CANDIDATE_FACTORS)
    dummy_filled, _ = impute_missing(dummy_df)
    splits = list(sgkf.split(dummy_filled.to_numpy(), labels, groups=groups))

    selected: list[str] = []
    remaining = list(CANDIDATE_FACTORS)
    history: list[tuple[str, dict]] = []

    while remaining:
        best_factor, best_score, best_metrics = None, -1.0, None
        for candidate in remaining:
            trial_factors = tuple(selected + [candidate])
            df, _, _ = build_normalized_matrix(rows, thresholds, trial_factors)
            filled, _ = impute_missing(df)
            X = filled[list(trial_factors)].to_numpy()
            metrics = _cv_score(X, labels, groups, make_model, splits)
            score = metrics["auc"] if metrics["auc"] is not None else -1.0
            if score > best_score:
                best_factor, best_score, best_metrics = candidate, score, metrics
        selected.append(best_factor)
        remaining.remove(best_factor)
        history.append((best_factor, best_metrics))
        print(f"  [{model_name}] +{len(selected):2d} {best_factor:30s} AUC={best_metrics['auc']:.3f} recall={best_metrics['recall']:.3f} ambiguous%={best_metrics['ambiguous_pct']:.0f}")

    return history


def main() -> None:
    rows = _load_rows()
    cfg = yaml.safe_load(CORRIDOR_CONFIG_PATH.read_text(encoding="utf-8"))
    thresholds = dict(cfg["landslide_hazard_thresholds"])
    thresholds["freeze_thaw_cycle_count"] = {"low": 0, "high": 20}
    thresholds["rain_on_snow_score"] = {"low": 0, "high": 100}

    all_histories = {}
    for model_name, make_model in MODELS.items():
        print(f"=== {model_name} forward selection ===")
        history = forward_selection(rows, thresholds, model_name, make_model)
        all_histories[model_name] = history
        print()

    print("=== Checkpoint summary (AUC / recall / ambiguous%) ===")
    header = "size | " + " | ".join(f"{m:28s}" for m in MODELS)
    print(header)
    for size in CHECKPOINT_SIZES:
        if size > len(CANDIDATE_FACTORS):
            continue
        row_str = f"{size:4d} | "
        for model_name in MODELS:
            _, metrics = all_histories[model_name][size - 1]
            row_str += f"AUC={metrics['auc']:.3f} R={metrics['recall']:.3f} A={metrics['ambiguous_pct']:.0f}% | "
        print(row_str)

    out_path = Path(__file__).parent / "output" / "feature_selection_search.json"
    out_path.write_text(json.dumps({
        m: [{"factor": f, **metrics} for f, metrics in h] for m, h in all_histories.items()
    }, indent=2), encoding="utf-8")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
