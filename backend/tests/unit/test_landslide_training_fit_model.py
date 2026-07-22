import random

import numpy as np
import pytest

from scripts.landslide_training.fit_model import FACTOR_NAMES, build_normalized_matrix, impute_missing, run_training

THRESHOLDS = {name: {"low": 0.0, "high": 10.0} for name in FACTOR_NAMES}
CURRENT_WEIGHTS = {name: 1.0 / len(FACTOR_NAMES) for name in FACTOR_NAMES}


def _row(point_id: str, label: int, value: float, **overrides) -> dict:
    row = {"point_id": point_id, "label": label}
    row.update({name: value for name in FACTOR_NAMES})
    row.update(overrides)
    return row


def test_build_normalized_matrix_maps_raw_values_into_zero_one():
    rows = [_row("a", 1, 5.0), _row("b", 0, 0.0)]
    df, labels, availability = build_normalized_matrix(rows, THRESHOLDS)
    assert df.loc[0, "slope"] == pytest.approx(0.5)
    assert df.loc[1, "slope"] == pytest.approx(0.0)
    assert list(labels) == [1, 0]
    assert availability["slope"] == 100.0


def test_build_normalized_matrix_none_becomes_nan_not_zero():
    rows = [_row("a", 1, 5.0, insar_deformation=None)]
    df, _labels, availability = build_normalized_matrix(rows, THRESHOLDS)
    assert np.isnan(df.loc[0, "insar_deformation"])
    assert availability["insar_deformation"] == 0.0


def test_impute_missing_fills_with_column_median_and_reports_it():
    rows = [
        _row("a", 1, 2.0, twi=None),
        _row("b", 0, 8.0, twi=6.0),
        _row("c", 0, 8.0, twi=2.0),
    ]
    df, _labels, _availability = build_normalized_matrix(rows, THRESHOLDS)
    filled, medians = impute_missing(df)
    assert not filled["twi"].isna().any()
    # median of the two real normalized values (0.6, 0.2) is 0.4
    assert medians["twi"] == pytest.approx(0.4)
    assert filled.loc[0, "twi"] == pytest.approx(0.4)


def test_impute_missing_uses_neutral_midpoint_when_column_entirely_missing():
    rows = [_row("a", 1, 5.0, bare_soil_index=None), _row("b", 0, 5.0, bare_soil_index=None)]
    df, _labels, _availability = build_normalized_matrix(rows, THRESHOLDS)
    filled, medians = impute_missing(df)
    assert medians["bare_soil_index"] == 0.5
    assert (filled["bare_soil_index"] == 0.5).all()


def test_run_training_recovers_separable_signal_with_high_auc():
    rng = random.Random(2)
    rows = []
    for i in range(40):
        label = 1 if i < 20 else 0
        base = 8.0 if label == 1 else 2.0
        # 1 degree (~111km) apart -- comfortably distinct ~20km spatial
        # blocks, so spatial-block CV isn't group-starved in this test.
        row = {"point_id": f"p{i}", "label": label, "lat": 30.0 + i * 1.0, "lon": 70.0}
        for name in FACTOR_NAMES:
            row[name] = base + rng.uniform(-0.5, 0.5)
        rows.append(row)

    result = run_training(rows, THRESHOLDS, CURRENT_WEIGHTS, cv_folds=5)
    assert result.n_samples == 40
    assert result.n_positives == 20
    assert result.n_negatives == 20
    assert result.mean_auc > 0.9
    # proposed weights should sum to the same total as the current weights
    # (disclosed-not-renormalized-to-1.0 convention, matches the live
    # engine's own freeze_thaw_frequency precedent).
    assert sum(result.proposed_weights.values()) == pytest.approx(sum(CURRENT_WEIGHTS.values()), rel=1e-6)


def test_run_training_stays_near_uniform_on_degenerate_zero_signal():
    # every factor identical across all points -> logistic regression can't
    # separate classes -> coefficients are all ~equal (tiny L2-regularization
    # noise, not exactly zero) -> proposed weights must not blow up or
    # collapse to one dominant factor; they should land close to the
    # already-uniform current weights, not diverge from them.
    rows = [
        {"point_id": f"p{i}", "label": i % 2, "lat": 30.0 + i * 1.0, "lon": 70.0, **{name: 5.0 for name in FACTOR_NAMES}}
        for i in range(10)
    ]
    result = run_training(rows, THRESHOLDS, CURRENT_WEIGHTS, cv_folds=2)
    for name in FACTOR_NAMES:
        assert result.proposed_weights[name] == pytest.approx(CURRENT_WEIGHTS[name], abs=1e-3)


def test_run_training_falls_back_to_current_weights_when_coefficients_sum_to_exactly_zero(monkeypatch):
    # Directly exercise the coef_sum<=0 fallback branch (division-by-zero
    # guard) without relying on sklearn happening to produce exact zeros.
    import numpy as np
    from scripts.landslide_training import fit_model as fit_model_module

    class _ZeroCoefModel:
        def __init__(self, *args, **kwargs):
            self.coef_ = np.zeros((1, len(FACTOR_NAMES)))

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    monkeypatch.setattr(fit_model_module, "LogisticRegression", _ZeroCoefModel)
    rows = [
        {"point_id": f"p{i}", "label": i % 2, "lat": 30.0 + i * 1.0, "lon": 70.0, **{name: 5.0 for name in FACTOR_NAMES}}
        for i in range(10)
    ]
    result = run_training(rows, THRESHOLDS, CURRENT_WEIGHTS, cv_folds=2)
    assert result.proposed_weights == CURRENT_WEIGHTS
