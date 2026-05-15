"""Tests for leakage-safe stacking utilities."""

from collections import OrderedDict

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.stacking import (
    evaluate_meta_learners,
    generate_stacking_meta_features,
    get_default_meta_learners,
    predict_stacking_proba,
)
from src.validation import validate_probability_predictions


def _stacking_frame() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    X, y = make_classification(
        n_samples=90,
        n_features=7,
        n_informative=4,
        n_redundant=1,
        weights=[0.58, 0.42],
        random_state=42,
    )
    X_test, _ = make_classification(
        n_samples=20,
        n_features=7,
        n_informative=4,
        n_redundant=1,
        weights=[0.58, 0.42],
        random_state=7,
    )
    columns = pd.Index([f"feature_{i}" for i in range(7)])
    return pd.DataFrame(X, columns=columns), pd.Series(y), pd.DataFrame(X_test, columns=columns)


def _small_base_learners() -> OrderedDict[str, object]:
    return OrderedDict(
        {
            "LogisticRegression": LogisticRegression(max_iter=500, random_state=42),
            "DecisionTree": DecisionTreeClassifier(max_depth=4, random_state=42),
            "RandomForest": RandomForestClassifier(
                n_estimators=20,
                max_depth=5,
                random_state=42,
                n_jobs=1,
            ),
        }
    )


def test_generate_stacking_meta_features_shapes_probabilities_and_oof_columns():
    X, y, X_test = _stacking_frame()
    base_learners = _small_base_learners()

    meta = generate_stacking_meta_features(base_learners, X, y, X_test, cv=3, random_state=42)

    assert list(meta.train.columns) == list(base_learners.keys())
    assert list(meta.test.columns) == list(base_learners.keys())
    assert meta.train.shape == (len(X), len(base_learners))
    assert meta.test.shape == (len(X_test), len(base_learners))
    assert list(meta.fitted_base_learners) == list(base_learners.keys())
    assert meta.base_correlation.shape == (len(base_learners), len(base_learners))
    assert all(0.0 <= auc <= 1.0 for auc in meta.base_oof_auc.values())

    for column in meta.train.columns:
        validate_probability_predictions(meta.train[column].to_numpy(), expected_rows=len(X))
        validate_probability_predictions(meta.test[column].to_numpy(), expected_rows=len(X_test))


def test_meta_learner_evaluation_selects_best_and_predicts_valid_probabilities():
    X, y, X_test = _stacking_frame()
    meta = generate_stacking_meta_features(_small_base_learners(), X, y, X_test, cv=3, random_state=42)
    best_base_auc = max(meta.base_oof_auc.values())

    evaluation = evaluate_meta_learners(
        get_default_meta_learners(random_state=42),
        meta.train,
        y,
        best_base_auc=best_base_auc,
        cv=3,
        random_state=42,
    )
    stacking_test_predictions = predict_stacking_proba(evaluation.best_estimator, meta.test)

    assert evaluation.best_name in set(evaluation.summary["meta_learner"])
    assert evaluation.best_result.val_auc_mean == pytest.approx(evaluation.summary.loc[0, "val_auc_mean"])
    assert "overfit_gap" in evaluation.summary.columns
    validate_probability_predictions(stacking_test_predictions, expected_rows=len(X_test))


def test_generate_stacking_meta_features_rejects_empty_base_learners():
    X, y, X_test = _stacking_frame()

    with pytest.raises(ValueError, match="At least one base learner"):
        generate_stacking_meta_features({}, X, y, X_test, cv=3)
