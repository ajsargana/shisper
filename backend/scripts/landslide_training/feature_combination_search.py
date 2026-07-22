#!/usr/bin/env python
"""Exhaustive combination search over the 11 factors NOT in the fixed
"base 5" (rainfall_7d, historical_landslide_density, seismic_activity,
monthly_rainfall_anomaly, distance_to_fault_km -- consistently top-ranked
across all three model types in `feature_selection_search.py`'s greedy
search) and NOT in the 5-factor DEM cluster (slope, curvature,
terrain_roughness, relative_relief, twi), which is collapsed into a single
`dem_composite` factor via PCA rather than kept as 5 separate, severely
collinear inputs (slope vs twi r=-0.916 -- TWI is mathematically derived
from slope; terrain_roughness vs relative_relief r=0.973).

Collapsing the DEM cluster is what makes exhaustive search tractable here:
2^21 combinations (the full factor count) is computationally infeasible,
but 2^11 = 2048 (base 5 + dem_composite always included, 11 remaining
factors freely in/out) is not -- every single combination gets tested,
not a greedy approximation.

Checkpointed to a JSONL file, one line per (model, combination) result,
appended and flushed immediately -- 2048 combos x 3 models is a genuinely
long-running search (confirmed live: a first attempt without this got
killed by the harness's background-runtime ceiling with zero results to
show for real compute already spent, because it buffered everything in
memory and only wrote output at the very end). Re-running this script
resumes from the checkpoint instead of redoing completed (model, combo)
pairs -- same pattern this codebase already uses everywhere else
long-running work happens (train_landslide_weights.py,
patch_landslide_training_rows.py).

Run via `docker compose exec -T backend python -u
scripts/landslide_training/feature_combination_search.py` -- the `-u`
matters: stdout is fully buffered (not line-buffered) when not attached to
a real terminal, so without it, progress prints never actually reach the
log file until the process exits."""

import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np
import yaml
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from scripts.landslide_training.fit_model import build_normalized_matrix, impute_missing, spatial_block_ids

ROWS_PATH = Path(__file__).parent / "output" / "kkh172patch2_rows_slope_stability_toe_erosion_soilmoisture.json"
CYCLE_COUNT_PATH = Path("/tmp/cycle_count_test.json")
CORRIDOR_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "corridors" / "thakot_dasu_kkh.yaml"
CHECKPOINT_PATH = Path(__file__).parent / "output" / "feature_combination_search_v3.jsonl"

DEM_CLUSTER = ("slope", "curvature", "terrain_roughness", "relative_relief", "twi")
# Updated base 5, re-derived after toe_erosion_proxy went from 0% (inert
# constant) to real real per-point river-distance data -- it's now the
# universal #1 pick across all three models (previously rainfall_7d held
# that spot), so it's promoted into the fixed base; slope_stability_factor
# and monthly_rainfall_anomaly (the old base members it displaced) move
# back into the optional pool to let the exhaustive search reconfirm their
# value rather than assume it. Picked by lowest average rank across L2/RF/GB
# in feature_selection_search.py's re-run greedy search.
BASE_5 = ("toe_erosion_proxy", "rainfall_7d", "historical_landslide_density", "seismic_activity", "distance_to_fault_km")
OPTIONAL_POOL = (
    "soil_moisture", "vegetation_loss", "bare_soil_index", "drainage_density",
    "insar_deformation", "freeze_thaw_frequency",
    "freeze_thaw_cycle_count", "deforestation_history", "lithology_susceptibility",
    "slope_stability_factor", "monthly_rainfall_anomaly",
)

# Lighter than the greedy search's hyperparameters (300/200 estimators) --
# a deliberate speed/precision tradeoff for this much larger 2048x3 sweep;
# relative comparisons between combinations are what this search is for,
# not the exact final numbers (a promising combination found here should be
# re-verified at full hyperparameters before being trusted for anything
# beyond ranking).
MODELS = {
    "L2 Logistic": lambda: LogisticRegression(max_iter=2000),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=120, max_depth=5, min_samples_leaf=3, random_state=42),
    "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.08, random_state=42),
}


def _load_rows() -> list[dict]:
    rows = json.loads(ROWS_PATH.read_text(encoding="utf-8"))
    cycle_by_point = {r["point_id"]: r["cycle_count"] for r in json.loads(CYCLE_COUNT_PATH.read_text(encoding="utf-8"))}
    for r in rows:
        r["freeze_thaw_cycle_count"] = cycle_by_point.get(r["point_id"])
    return rows


def _build_dem_composite(rows: list[dict], thresholds: dict) -> tuple[np.ndarray, dict]:
    df, _, _ = build_normalized_matrix(rows, thresholds, DEM_CLUSTER)
    filled, _ = impute_missing(df)
    X = filled[list(DEM_CLUSTER)].to_numpy()
    pca = PCA(n_components=1)
    component = pca.fit_transform(X).ravel()
    labels = np.array([r["label"] for r in rows])
    if np.corrcoef(component, labels)[0, 1] < 0:
        component = -component
    component = (component - component.min()) / (component.max() - component.min())
    loadings = dict(zip(DEM_CLUSTER, pca.components_[0]))
    explained = float(pca.explained_variance_ratio_[0])
    return component, {"explained_variance_ratio": explained, "loadings": loadings}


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


def _load_checkpoint() -> set[tuple[str, tuple[str, ...]]]:
    if not CHECKPOINT_PATH.exists():
        return set()
    done = set()
    for line in CHECKPOINT_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        done.add((entry["model"], tuple(sorted(entry["optional_factors"]))))
    return done


def main() -> None:
    rows = _load_rows()
    cfg = yaml.safe_load(CORRIDOR_CONFIG_PATH.read_text(encoding="utf-8"))
    thresholds = dict(cfg["landslide_hazard_thresholds"])
    thresholds["freeze_thaw_cycle_count"] = {"low": 0, "high": 20}

    dem_composite, dem_info = _build_dem_composite(rows, thresholds)
    print("dem_composite PCA: explained_variance_ratio=%.3f" % dem_info["explained_variance_ratio"], flush=True)
    for name, loading in sorted(dem_info["loadings"].items(), key=lambda kv: -abs(kv[1])):
        print(f"  {name:20s} loading={loading:+.3f}", flush=True)

    fixed_factors = BASE_5
    df_fixed, _, _ = build_normalized_matrix(rows, thresholds, fixed_factors)
    filled_fixed, _ = impute_missing(df_fixed)
    X_fixed_base = filled_fixed[list(fixed_factors)].to_numpy()
    X_fixed = np.column_stack([X_fixed_base, dem_composite])

    optional_df, _, _ = build_normalized_matrix(rows, thresholds, OPTIONAL_POOL)
    optional_filled, _ = impute_missing(optional_df)

    labels = np.array([r["label"] for r in rows])
    groups = spatial_block_ids(np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]))
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(X_fixed, labels, groups=groups))

    n = len(OPTIONAL_POOL)
    total_combos = 2 ** n
    already_done = _load_checkpoint()
    total_work = total_combos * len(MODELS)
    print(f"{total_combos} combinations x {len(MODELS)} models = {total_work} total (model, combo) pairs; "
          f"{len(already_done)} already checkpointed", flush=True)

    checkpoint_file = CHECKPOINT_PATH.open("a", encoding="utf-8")
    done_count = len(already_done)
    combo_index = 0
    for r_size in range(n + 1):
        for combo in itertools.combinations(range(n), r_size):
            combo_index += 1
            optional_names = sorted(OPTIONAL_POOL[i] for i in combo)
            if optional_names:
                X_optional = optional_filled[optional_names].to_numpy()
                X = np.column_stack([X_fixed, X_optional])
            else:
                X = X_fixed
            for model_name, make_model in MODELS.items():
                key = (model_name, tuple(optional_names))
                if key in already_done:
                    continue
                metrics = _cv_score(X, labels, groups, make_model, splits)
                entry = {
                    "model": model_name, "optional_factors": optional_names,
                    "total_factors": len(fixed_factors) + 1 + len(optional_names), **metrics,
                }
                checkpoint_file.write(json.dumps(entry) + "\n")
                checkpoint_file.flush()
                done_count += 1
                if done_count % 200 == 0:
                    print(f"  {done_count}/{total_work} pairs done (combo {combo_index}/{total_combos})", flush=True)
    checkpoint_file.close()
    print(f"done -- {done_count}/{total_work} pairs in {CHECKPOINT_PATH}", flush=True)


if __name__ == "__main__":
    main()
