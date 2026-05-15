"""Tests for baseline model registry and validation utilities."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.models import ModelRegistry
from src.validation import (
    build_cv_summary,
    evaluate_model_cv,
    get_stratified_cv,
    validate_probability_predictions,
)


def _classification_frame() -> tuple[pd.DataFrame, pd.Series]:
    X, y = make_classification(
        n_samples=80,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        weights=[0.55, 0.45],
        random_state=42,
    )
    return pd.DataFrame(X, columns=[f"feature_{i}" for i in range(6)]), pd.Series(y)


def test_baseline_registry_contains_seeded_expected_models():
    models = ModelRegistry.get_baseline_models()

    assert list(models) == ["LogisticRegression", "DecisionTree", "RandomForest"]
    for model in models.values():
        params = model.get_params()
        if "random_state" in params:
            assert params["random_state"] == 42
    assert models["RandomForest"].get_params()["n_jobs"] == -1


def test_advanced_registry_contains_seeded_expected_models():
    pytest.importorskip("xgboost")
    pytest.importorskip("lightgbm")
    pytest.importorskip("catboost")

    models = ModelRegistry.get_advanced_models()

    assert list(models) == ["XGBoost", "LightGBM", "CatBoost"]
    xgboost_params = models["XGBoost"].get_params()  # type: ignore[attr-defined]
    lightgbm_params = models["LightGBM"].get_params()  # type: ignore[attr-defined]
    catboost_params = models["CatBoost"].get_params()  # type: ignore[attr-defined]

    assert xgboost_params["random_state"] == 42
    assert xgboost_params["n_jobs"] == -1
    assert xgboost_params["eval_metric"] == "auc"
    assert lightgbm_params["random_state"] == 42
    assert lightgbm_params["n_jobs"] == -1
    assert catboost_params["random_seed"] == 42
    assert catboost_params["eval_metric"] == "AUC"
    assert catboost_params["allow_writing_files"] is False


def test_get_stratified_cv_preserves_class_balance():
    _, y = _classification_frame()
    cv = get_stratified_cv(n_splits=5, random_state=42)

    assert isinstance(cv, StratifiedKFold)
    fold_rates = [float(y.iloc[val_idx].mean()) for _, val_idx in cv.split(np.zeros(len(y)), y)]

    assert max(fold_rates) - min(fold_rates) < 0.15


def test_evaluate_model_cv_returns_train_validation_metrics_and_probabilities():
    X, y = _classification_frame()
    model = ModelRegistry.get_baseline_models()["LogisticRegression"]

    result = evaluate_model_cv(model, X, y, cv=5, random_state=42, n_jobs=1)

    assert result.model_name == "LogisticRegression"
    assert result.n_splits == 5
    assert result.feature_count == X.shape[1]
    assert len(result.fold_metrics) == 5
    assert len(result.oof_predictions) == len(y)
    assert 0.0 <= result.val_auc_mean <= 1.0
    assert 0.0 <= result.train_auc_mean <= 1.0
    assert result.overfit_gap == pytest.approx(result.train_auc_mean - result.val_auc_mean)
    validate_probability_predictions(result.oof_predictions, expected_rows=len(y))


def test_build_cv_summary_has_required_tracking_columns():
    X, y = _classification_frame()
    models = {"LogisticRegression": ModelRegistry.get_baseline_models()["LogisticRegression"]}
    results = [evaluate_model_cv(model, X, y, cv=5, random_state=42, n_jobs=1) for model in models.values()]

    summary = build_cv_summary(results)

    required_columns = {
        "model_name",
        "train_auc_mean",
        "val_auc_mean",
        "val_auc_std",
        "auc_ci95_low",
        "auc_ci95_high",
        "overfit_gap",
        "feature_count",
        "cv_folds",
        "time_seconds",
    }
    assert required_columns.issubset(summary.columns)
    assert summary.loc[0, "cv_folds"] == 5


def test_validate_probability_predictions_rejects_invalid_values():
    with pytest.raises(ValueError, match="probability range"):
        validate_probability_predictions(np.array([0.2, 1.2]), expected_rows=2)

    with pytest.raises(ValueError, match="Expected 3 predictions"):
        validate_probability_predictions(np.array([0.2, 0.8]), expected_rows=3)
