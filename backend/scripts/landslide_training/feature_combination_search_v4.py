#!/usr/bin/env python
"""Exhaustive combination search v4 -- re-run with the snowmelt / rain-on-snow
feature (`rain_on_snow_score`, snowmelt.py) added, and a deliberately *minimal*
fixed base so the search re-earns every other factor from scratch rather than
assuming v3's base 5.

Fixed base (always included), per the operator's spec "all DEM-related things,
soil moisture, one more, NOT rain as base":
  - `dem_composite`  -- the 5-factor DEM cluster (slope, curvature,
    terrain_roughness, relative_relief, twi) collapsed via PCA into one factor,
    same as v3 (they are severely collinear -- slope vs twi r=-0.916).
  - `soil_moisture`  -- the wetness state.
  - `slope_stability_factor` -- the "one more": the real infinite-slope factor
    of safety (slope + thaw depth + moisture + SoilGrids texture), the single
    strongest physical composite in the set.

Everything else -- INCLUDING `rain_on_snow_score` and the old v3 base members
(rainfall_7d, seismic_activity, historical_landslide_density,
distance_to_fault_km, toe_erosion_proxy) -- goes in the free optional pool:
2^14 = 16384 combinations x 3 models = 49152 (model, combo) fits. The point is
to see whether rain-on-snow adds signal *independent* of rainfall_7d, and to
reconfirm the base 5 rather than inherit it.

Runs the fits across CPU workers (multiprocessing.Pool). Checkpointed to JSONL,
one line per (model, combo), flushed as results arrive -- re-running resumes
from the checkpoint. Normalization thresholds are the corridor's real
`landslide_hazard_thresholds` (transcribed from the dataset README's data
dictionary -- the deployed `config/corridors/thakot_dasu_kkh.yaml` is not in
this tree), so raw values map to the same [0,1] hazard space the live engine
uses. rain_on_snow_score is 0-100 -> low 0 / high 100.

Run: `python -u scripts/landslide_training/feature_combination_search_v4.py`
(`-u` so progress reaches the log under non-tty buffering). `--workers N` to
cap parallelism (default: all CPUs)."""

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import multiprocessing as mp

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from scripts.landslide_training.fit_model import build_normalized_matrix, impute_missing, spatial_block_ids

ROWS_PATH = Path(__file__).parent / "output" / "kkh172patch2_rows_slope_stability_toe_erosion_soilmoisture_rain_on_snow.json"
CHECKPOINT_PATH = Path(__file__).parent / "output" / "feature_combination_search_v4.jsonl"

# Real normalization thresholds, transcribed from the dataset README's
# field-by-field data dictionary (config/corridors/thakot_dasu_kkh.yaml's
# landslide_hazard_thresholds -- not in this tree). low > high == inverted
# (smaller raw = more hazardous).
THRESHOLDS = {
    "slope": {"low": 0, "high": 45},
    "curvature": {"low": 0.01, "high": -0.01},
    "terrain_roughness": {"low": 0, "high": 15},
    "relative_relief": {"low": 0, "high": 300},
    "twi": {"low": 3, "high": 12},
    "rainfall_7d": {"low": 0, "high": 200},
    "monthly_rainfall_anomaly": {"low": -30, "high": 100},
    "soil_moisture": {"low": 0.05, "high": 0.45},
    "vegetation_loss": {"low": 0, "high": -0.3},
    "bare_soil_index": {"low": -0.2, "high": 0.3},
    "insar_deformation": {"low": 0, "high": 30},
    "drainage_density": {"low": 0, "high": 5},
    "toe_erosion_proxy": {"low": 0, "high": 1},
    "freeze_thaw_frequency": {"low": 0, "high": 3},
    "deforestation_history": {"low": 0, "high": 40},
    "lithology_susceptibility": {"low": 0, "high": 1},
    "seismic_activity": {"low": 0, "high": 1},
    "distance_to_fault_km": {"low": 20, "high": 0},
    "road_proximity_km": {"low": 5, "high": 0},
    "historical_landslide_density": {"low": 0, "high": 3},
    "slope_stability_factor": {"low": 4.0, "high": 1.0},
    "rain_on_snow_score": {"low": 0, "high": 100},
}

DEM_CLUSTER = ("slope", "curvature", "terrain_roughness", "relative_relief", "twi")
BASE_SINGLE = ("soil_moisture", "slope_stability_factor")  # + dem_composite, all always-in
OPTIONAL_POOL = (
    "rainfall_7d", "monthly_rainfall_anomaly", "vegetation_loss", "bare_soil_index",
    "drainage_density", "toe_erosion_proxy", "insar_deformation", "freeze_thaw_frequency",
    "deforestation_history", "lithology_susceptibility", "seismic_activity",
    "distance_to_fault_km", "historical_landslide_density", "rain_on_snow_score",
)

MODELS = {
    "L2 Logistic": lambda: LogisticRegression(max_iter=2000),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=120, max_depth=5, min_samples_leaf=3, random_state=42),
    "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=100, max_depth=2, learning_rate=0.08, random_state=42),
}

# Per-worker globals (populated by _init in each process).
_G: dict = {}


def _build_dem_composite(rows: list[dict]) -> np.ndarray:
    df, _, _ = build_normalized_matrix(rows, THRESHOLDS, DEM_CLUSTER)
    filled, _ = impute_missing(df)
    X = filled[list(DEM_CLUSTER)].to_numpy()
    pca = PCA(n_components=1)
    component = pca.fit_transform(X).ravel()
    labels = np.array([r["label"] for r in rows])
    if np.corrcoef(component, labels)[0, 1] < 0:
        component = -component
    return (component - component.min()) / (component.max() - component.min())


def _init(x_fixed, optional_matrix, optional_names, labels, groups, splits) -> None:
    _G["x_fixed"] = x_fixed
    _G["optional_matrix"] = optional_matrix
    _G["optional_index"] = {name: i for i, name in enumerate(optional_names)}
    _G["labels"] = labels
    _G["groups"] = groups
    _G["splits"] = splits


def _cv_score(X, make_model) -> dict:
    labels, splits = _G["labels"], _G["splits"]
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
    ambiguous = 100.0 * np.sum((all_proba_arr > 35) & (all_proba_arr < 65)) / len(all_proba_arr)
    return {"auc": auc, "recall": float(np.mean(recalls)), "ambiguous_pct": float(ambiguous)}


def _eval_combo(optional_names: tuple[str, ...]) -> list[dict]:
    """One task: evaluate every model for a single combination. Returns one
    entry per model (the main process filters already-checkpointed ones)."""
    if optional_names:
        cols = [_G["optional_index"][n] for n in optional_names]
        X = np.column_stack([_G["x_fixed"], _G["optional_matrix"][:, cols]])
    else:
        X = _G["x_fixed"]
    out = []
    for model_name, make_model in MODELS.items():
        metrics = _cv_score(X, make_model)
        out.append({
            "model": model_name, "optional_factors": list(optional_names),
            "total_factors": 3 + len(optional_names), **metrics,
        })
    return out


def _load_done() -> set:
    if not CHECKPOINT_PATH.exists():
        return set()
    done = set()
    for line in CHECKPOINT_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            e = json.loads(line)
            done.add((e["model"], tuple(sorted(e["optional_factors"]))))
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=mp.cpu_count())
    args = ap.parse_args()

    rows = json.loads(ROWS_PATH.read_text(encoding="utf-8"))
    labels = np.array([r["label"] for r in rows])
    groups = spatial_block_ids(np.array([r["lat"] for r in rows]), np.array([r["lon"] for r in rows]))

    dem_composite = _build_dem_composite(rows)
    base_df, _, _ = build_normalized_matrix(rows, THRESHOLDS, BASE_SINGLE)
    base_filled, _ = impute_missing(base_df)
    x_fixed = np.column_stack([base_filled[list(BASE_SINGLE)].to_numpy(), dem_composite])

    opt_df, _, _ = build_normalized_matrix(rows, THRESHOLDS, OPTIONAL_POOL)
    opt_filled, _ = impute_missing(opt_df)
    optional_matrix = opt_filled[list(OPTIONAL_POOL)].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(sgkf.split(x_fixed, labels, groups=groups))

    n = len(OPTIONAL_POOL)
    total_combos = 2 ** n
    done = _load_done()
    total_work = total_combos * len(MODELS)
    print(f"base: dem_composite + {' + '.join(BASE_SINGLE)}", flush=True)
    print(f"optional pool ({n}): {', '.join(OPTIONAL_POOL)}", flush=True)
    print(f"{total_combos} combos x {len(MODELS)} models = {total_work} fits; "
          f"{len(done)} already checkpointed; {args.workers} workers", flush=True)

    all_combos = [
        tuple(sorted(OPTIONAL_POOL[i] for i in combo))
        for r_size in range(n + 1) for combo in itertools.combinations(range(n), r_size)
    ]
    pending = [c for c in all_combos if any((m, c) not in done for m in MODELS)]
    print(f"{len(pending)} combos still to run", flush=True)

    written = len(done)
    with CHECKPOINT_PATH.open("a", encoding="utf-8") as ckpt, mp.Pool(
        processes=args.workers, initializer=_init,
        initargs=(x_fixed, optional_matrix, OPTIONAL_POOL, labels, groups, splits),
    ) as pool:
        for entries in pool.imap_unordered(_eval_combo, pending, chunksize=8):
            for e in entries:
                if (e["model"], tuple(sorted(e["optional_factors"]))) in done:
                    continue
                ckpt.write(json.dumps(e) + "\n")
                written += 1
            ckpt.flush()
            if written % 500 < len(MODELS):
                print(f"  ~{written}/{total_work} fits written", flush=True)

    print(f"done -- {written}/{total_work} fits in {CHECKPOINT_PATH}", flush=True)
    _print_top()


def _print_top(k: int = 15) -> None:
    entries = [json.loads(ln) for ln in CHECKPOINT_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scored = [e for e in entries if e.get("auc") is not None]
    scored.sort(key=lambda e: e["auc"], reverse=True)
    print(f"\n=== top {k} by CV AUC ===", flush=True)
    for e in scored[:k]:
        ros = "rain_on_snow_score" in e["optional_factors"]
        print(f"  AUC={e['auc']:.3f} recall={e['recall']:.3f} n={e['total_factors']:2d} "
              f"{e['model']:18s} {'[+ROS]' if ros else '     '} {e['optional_factors']}", flush=True)


if __name__ == "__main__":
    main()
