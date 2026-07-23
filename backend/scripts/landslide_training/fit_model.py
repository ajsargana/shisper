"""Normalize -> L2-logistic-regression fit -> cross-validated metrics ->
weight recipe. Deliberately mirrors the live engine's own normalization
(`glof_risk_engine.core.normalize`) rather than sklearn's StandardScaler, so
fitted coefficients stay in the same [0,1]-normalized-hazard-direction space
as the hand-set `landslide_hazard_weights` -- comparable side by side, not
two different unit systems. See the literature review doc's "Additional
Research" section for why L2-logistic regression was chosen over RF/XGBoost
here (small n, need for an auditable weight vector)."""

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix, recall_score, roc_auc_score

from app.plugins.glof_risk_engine.core import normalize

SPATIAL_BLOCK_KM = 20.0

FACTOR_NAMES = (
    "slope", "curvature", "terrain_roughness", "relative_relief", "twi",
    "rainfall_7d", "monthly_rainfall_anomaly", "soil_moisture",
    "vegetation_loss", "bare_soil_index", "drainage_density",
    "toe_erosion_proxy", "insar_deformation", "freeze_thaw_frequency",
    "deforestation_history", "lithology_susceptibility", "seismic_activity",
    "distance_to_fault_km", "road_proximity_km", "historical_landslide_density",
    # 21st factor: real infinite-slope factor of safety combining slope,
    # active-layer thaw depth, moisture, and (where available) real
    # per-point SoilGrids texture -- see backtest.py's
    # `_historical_slope_stability_factor`. Not yet wired into the live
    # scoring engine (glof_risk_engine/service.py), calibration-only for now.
    "slope_stability_factor",
    # 22nd factor: real snowmelt / rain-on-snow forcing at the true segment
    # elevation -- see landslide_hazard_engine/snowmelt.py and the historical
    # reconstruction in add_rain_on_snow_feature.py. Promoted into the fit
    # after feature_combination_search_v4 showed it sweeps the L2 leaderboard
    # (the main model is L2 -- every L2 top-10 combo includes it) and lands in
    # 39/40 of the top-20-by-AUC and top-20-by-ambiguity rows. Live signal is
    # the non-authoritative `rain_on_snow_score` column; this fit produces the
    # weight to promote it to a real weighted factor.
    "rain_on_snow_score",
)


@dataclass
class FoldMetrics:
    auc: float | None
    recall: float
    tn: int
    fp: int
    fn: int
    tp: int


@dataclass
class TrainingResult:
    n_samples: int
    n_positives: int
    n_negatives: int
    availability_pct: dict[str, float]
    fold_metrics: list[FoldMetrics]
    mean_auc: float | None
    std_auc: float | None
    mean_recall: float
    proposed_weights: dict[str, float]
    current_weights: dict[str, float]
    imputed_medians: dict[str, float] = field(default_factory=dict)
    excluded_factors: tuple[str, ...] = ()


def build_normalized_matrix(
    rows: list[dict], thresholds: dict, factor_names: tuple[str, ...] = FACTOR_NAMES
) -> tuple[pd.DataFrame, np.ndarray, dict[str, float]]:
    """Returns (normalized_features_df, labels, availability_pct_per_factor).
    Missing raw values become NaN (never a silent 0) at this stage --
    `impute_missing` handles them explicitly afterward, so availability is
    still knowable before imputation obscures it. `factor_names` defaults to
    all 21 factors; pass a narrower tuple (see `run_training`'s
    `exclude_factors`) to fit on a subset -- e.g. when a factor's calibrated
    weight is judged unreliable (a real, disclosed methodological decision,
    not a data gap) and shouldn't influence the fit at all."""
    normalized_rows = []
    for row in rows:
        normalized = {}
        for name in factor_names:
            raw_value = row.get(name)
            if raw_value is None:
                normalized[name] = np.nan
            else:
                t = thresholds[name]
                normalized[name] = normalize(float(raw_value), t["low"], t["high"])
        normalized_rows.append(normalized)

    df = pd.DataFrame(normalized_rows, columns=list(factor_names))
    labels = np.array([row["label"] for row in rows])
    availability_pct = {name: float(100.0 * df[name].notna().mean()) for name in factor_names}
    return df, labels, availability_pct


def impute_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Per-factor median imputation, explicit and disclosed (see the
    `imputed_medians` field callers surface in the report) -- never a
    silent zero-fill, matching compute_risk_score's own
    "unavailable != 0" philosophy. A factor with zero real observations in
    this training set imputes to 0.5 (a neutral normalized midpoint) rather
    than raising, since that's a real, disclosable degenerate case (see
    `availability_pct` in the report for whether this happened)."""
    medians: dict[str, float] = {}
    filled = df.copy()
    for name in df.columns:
        median = df[name].median()
        if pd.isna(median):
            median = 0.5
        medians[name] = float(median)
        filled[name] = filled[name].fillna(median)
    return filled, medians


def spatial_block_ids(lats: np.ndarray, lons: np.ndarray, block_km: float = SPATIAL_BLOCK_KM) -> np.ndarray:
    """Assigns each point an integer group id for its `block_km`-sided
    lat/lon grid cell. Landslide points are spatially autocorrelated (nearby
    slopes share terrain/rainfall/geology), so a random per-point CV split
    (plain StratifiedKFold) puts near-duplicate neighbours in both the train
    and test fold of the same split -- the model "tests" on a point whose
    twin it already trained on, inflating CV metrics without that being a
    real out-of-region skill estimate. Grouping by a spatial block and
    keeping each block entirely in one fold (see `fit_and_evaluate`'s
    `StratifiedGroupKFold`) is the standard fix (Roberts et al. 2017).
    20km default exceeds a single storm/earthquake's typical triggering
    footprint, so blocks are unlikely to share the same triggering event."""
    lat_block = np.floor(lats / (block_km / 111.0)).astype(int)
    lon_deg_per_km = 111.0 * np.cos(np.radians(lats))
    lon_deg_per_km = np.where(lon_deg_per_km == 0, 1e-9, lon_deg_per_km)
    lon_block = np.floor(lons / (block_km / lon_deg_per_km)).astype(int)
    block_keys = [f"{la}_{lo}" for la, lo in zip(lat_block, lon_block)]
    _, group_ids = np.unique(block_keys, return_inverse=True)
    return group_ids


def fit_and_evaluate(
    df: pd.DataFrame, labels: np.ndarray, groups: np.ndarray, current_weights: dict[str, float],
    factor_names: tuple[str, ...] = FACTOR_NAMES, cv_folds: int = 5,
) -> tuple[list[FoldMetrics], dict[str, float]]:
    """Cross-validated fit, spatially blocked (see `spatial_block_ids`) so a
    fold's test points are never spatial neighbours of its train points.
    `cv_folds` is silently capped to the smaller class's count or the number
    of distinct spatial blocks, whichever is smaller (`StratifiedGroupKFold`
    needs at least `cv_folds` of each, and can't split a block across folds)
    -- disclosed via the returned fold count being smaller than requested,
    not a crash on a small/spatially-clustered training set. Unlike the
    per-class cap, the group cap can legitimately fall below 2 (e.g. every
    positive clustered in one 20km valley) -- that's a real "can't spatially
    cross-validate this sample" state, so it raises rather than silently
    forcing a fold count `StratifiedGroupKFold` can't satisfy."""
    n_per_class = min(np.bincount(labels))
    n_groups = len(np.unique(groups))
    effective_folds = min(cv_folds, int(n_per_class), n_groups)
    if effective_folds < 2:
        raise ValueError(
            f"cannot spatially cross-validate: only {n_groups} distinct "
            f"~{SPATIAL_BLOCK_KM:.0f}km spatial block(s) and {n_per_class} "
            "minimum-class member(s) available -- need at least 2 of each"
        )
    sgkf = StratifiedGroupKFold(n_splits=effective_folds, shuffle=True, random_state=42)

    X = df[list(factor_names)].to_numpy()
    fold_metrics: list[FoldMetrics] = []
    coefficients: list[np.ndarray] = []

    for train_idx, test_idx in sgkf.split(X, labels, groups=groups):
        # penalty="l2" is scikit-learn's own default -- left unspecified
        # rather than passed explicitly, since sklearn >=1.8 deprecates the
        # `penalty` string parameter in favor of `l1_ratio` (see its
        # FutureWarning); not passing it at all keeps this compatible with
        # both older (>=1.5, this project's floor) and newer sklearn.
        model = LogisticRegression(max_iter=1000)
        model.fit(X[train_idx], labels[train_idx])
        coefficients.append(model.coef_[0])

        y_pred = model.predict(X[test_idx])
        y_true = labels[test_idx]
        try:
            y_proba = model.predict_proba(X[test_idx])[:, 1]
            auc = float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else None
        except ValueError:
            auc = None
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        fold_metrics.append(FoldMetrics(
            auc=auc, recall=float(recall_score(y_true, y_pred, zero_division=0)),
            tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
        ))

    mean_abs_coef = np.mean(np.abs(np.array(coefficients)), axis=0)
    # Summed over ALL factors in `current_weights`, not just the
    # fitted `factor_names` subset -- an excluded factor's current weight
    # budget is redistributed across the factors actually fitted, not lost;
    # the caller sets the excluded factor's own proposed weight to 0.0
    # explicitly (see `run_training`).
    total_current_weight = sum(current_weights.values())
    coef_sum = float(np.sum(mean_abs_coef))
    if coef_sum <= 0:
        proposed_weights = {name: current_weights[name] for name in factor_names}  # degenerate fit (e.g. all-zero coefficients) -- fall back to current rather than divide by zero
    else:
        proposed_weights = {
            name: float(mean_abs_coef[i] / coef_sum * total_current_weight)
            for i, name in enumerate(factor_names)
        }
    return fold_metrics, proposed_weights


def run_training(
    rows: list[dict], thresholds: dict, current_weights: dict[str, float], cv_folds: int = 5,
    exclude_factors: tuple[str, ...] = (),
) -> TrainingResult:
    """`exclude_factors` drops the named factor(s) from the fit entirely --
    a real, disclosed methodological decision (e.g. a factor whose
    calibrated weight is judged unreliable, not merely low-availability;
    see `kkh172patch2_excl_road_proximity`'s metadata for a concrete case:
    `road_proximity_km`'s CV-fitted weight couldn't be trusted because real
    positives and the then-uniformly-sampled negatives had almost
    non-overlapping road-distance distributions, confounding the fit with
    how the two classes were sampled rather than isolating real hazard
    signal). Excluded factors still get `availability_pct` computed (so
    it's visible whether excluding one was also a low-availability call)
    and appear in the report with `proposed_weight=0.0`, never silently
    dropped from the table."""
    factor_names = tuple(name for name in FACTOR_NAMES if name not in exclude_factors)

    df, labels, availability_pct = build_normalized_matrix(rows, thresholds, factor_names)
    filled_df, medians = impute_missing(df)
    groups = spatial_block_ids(
        np.array([row["lat"] for row in rows]), np.array([row["lon"] for row in rows])
    )
    fold_metrics, proposed_weights = fit_and_evaluate(filled_df, labels, groups, current_weights, factor_names, cv_folds)

    # Excluded factors still get a disclosed availability figure (computed
    # against the full, unfiltered rows) even though they took no part in
    # the fit -- lets a reader see whether exclusion was *also* a
    # low-availability call, not just infer it from the factor's absence.
    if exclude_factors:
        _, _, full_availability_pct = build_normalized_matrix(rows, thresholds, FACTOR_NAMES)
        availability_pct = {**full_availability_pct, **availability_pct}
        proposed_weights = {**proposed_weights, **{name: 0.0 for name in exclude_factors}}

    aucs = [f.auc for f in fold_metrics if f.auc is not None]
    return TrainingResult(
        n_samples=len(rows),
        n_positives=int(np.sum(labels == 1)),
        n_negatives=int(np.sum(labels == 0)),
        availability_pct=availability_pct,
        fold_metrics=fold_metrics,
        mean_auc=float(np.mean(aucs)) if aucs else None,
        std_auc=float(np.std(aucs)) if aucs else None,
        mean_recall=float(np.mean([f.recall for f in fold_metrics])),
        proposed_weights=proposed_weights,
        current_weights={name: current_weights[name] for name in FACTOR_NAMES},
        imputed_medians=medians,
        excluded_factors=exclude_factors,
    )
