"""Leakage-safe stacking utilities for heart disease ensemble experiments."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping, cast

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.models import ModelRegistry
from src.validation import (
    CVEvaluationResult,
    evaluate_model_cv,
    get_stratified_cv,
    validate_probability_predictions,
)

RANDOM_STATE = 42


@dataclass(frozen=True)
class StackingMetaFeatures:
    """Train/test meta-features and fitted full-train base learners."""

    train: pd.DataFrame
    test: pd.DataFrame
    fitted_base_learners: OrderedDict[str, Any]
    base_oof_auc: OrderedDict[str, float]
    base_correlation: pd.DataFrame
    time_seconds: float


@dataclass(frozen=True)
class MetaLearnerEvaluation:
    """Meta-learner CV comparison and selected final estimator."""

    summary: pd.DataFrame
    results: OrderedDict[str, CVEvaluationResult]
    best_name: str
    best_estimator: Any
    best_result: CVEvaluationResult
    stacking_improvement: float
    stacking_improvement_pct: float


def get_default_base_learners(random_state: int = RANDOM_STATE) -> OrderedDict[str, Any]:
    """Return Task 8 base learners using tuned advanced defaults plus RF diversity.

    The model order is stable so reports and notebook columns remain reproducible.
    Advanced estimators come from ``ModelRegistry`` to stay aligned with Task 7.
    """
    base_learners = OrderedDict()
    base_learners.update(ModelRegistry.get_advanced_models(random_state=random_state))
    base_learners["RandomForest"] = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=random_state,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    return base_learners


def get_default_meta_learners(random_state: int = RANDOM_STATE) -> OrderedDict[str, Any]:
    """Return simple meta-learner candidates for stacking optimization."""
    return OrderedDict(
        {
            "LogisticRegression": LogisticRegression(
                max_iter=1000,
                random_state=random_state,
                solver="lbfgs",
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=100,
                max_depth=8,
                min_samples_leaf=3,
                random_state=random_state,
                n_jobs=-1,
                class_weight="balanced_subsample",
            ),
        }
    )


def generate_stacking_meta_features(
    base_learners: Mapping[str, Any],
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    X_test: pd.DataFrame,
    *,
    cv: int = 5,
    random_state: int = RANDOM_STATE,
) -> StackingMetaFeatures:
    """Generate leakage-safe OOF train and full-fit test meta-features.

    Sequence enforced by project rules:
    1. Fit clones of each base learner only on CV training folds.
    2. Store out-of-fold validation probabilities as train meta-features.
    3. Refit each base learner on the full training data.
    4. Predict test probabilities from the full-train base learner.
    """
    if not base_learners:
        raise ValueError("At least one base learner is required for stacking.")
    if X.empty or X_test.empty:
        raise ValueError("X and X_test must contain rows and columns.")

    X_frame = X.reset_index(drop=True)
    X_test_frame = X_test.reset_index(drop=True)
    y_series = pd.Series(y).reset_index(drop=True)
    if len(X_frame) != len(y_series):
        raise ValueError("X and y must contain the same number of rows.")

    splitter = get_stratified_cv(n_splits=cv, random_state=random_state)
    meta_train = pd.DataFrame(index=X_frame.index)
    meta_test = pd.DataFrame(index=X_test_frame.index)
    fitted_base_learners: OrderedDict[str, Any] = OrderedDict()
    base_oof_auc: OrderedDict[str, float] = OrderedDict()
    start_time = time.time()

    for learner_name, learner in base_learners.items():
        oof_predictions = np.zeros(len(X_frame), dtype=float)

        for train_idx, val_idx in splitter.split(X_frame, y_series):
            fold_estimator = cast(Any, clone(learner))
            fold_estimator.fit(X_frame.iloc[train_idx], y_series.iloc[train_idx])
            fold_predictions = _positive_class_probabilities(
                fold_estimator,
                X_frame.iloc[val_idx],
            )
            validate_probability_predictions(fold_predictions, expected_rows=len(val_idx))
            oof_predictions[val_idx] = fold_predictions

        validate_probability_predictions(oof_predictions, expected_rows=len(X_frame))
        meta_train[learner_name] = oof_predictions
        base_oof_auc[learner_name] = _roc_auc(y_series, oof_predictions)

        full_estimator = cast(Any, clone(learner))
        full_estimator.fit(X_frame, y_series)
        test_predictions = _positive_class_probabilities(full_estimator, X_test_frame)
        validate_probability_predictions(test_predictions, expected_rows=len(X_test_frame))
        meta_test[learner_name] = test_predictions
        fitted_base_learners[learner_name] = full_estimator

    return StackingMetaFeatures(
        train=meta_train,
        test=meta_test,
        fitted_base_learners=fitted_base_learners,
        base_oof_auc=base_oof_auc,
        base_correlation=meta_train.corr(),
        time_seconds=float(time.time() - start_time),
    )


def evaluate_meta_learners(
    meta_learners: Mapping[str, Any],
    meta_features: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    best_base_auc: float,
    cv: int = 5,
    random_state: int = RANDOM_STATE,
) -> MetaLearnerEvaluation:
    """Cross-validate meta-learners and select the best ROC-AUC candidate."""
    if not meta_learners:
        raise ValueError("At least one meta-learner is required.")

    results: OrderedDict[str, CVEvaluationResult] = OrderedDict()
    rows: list[dict[str, float | int | str]] = []
    for meta_name, meta_learner in meta_learners.items():
        result = evaluate_model_cv(
            meta_learner,
            meta_features,
            y,
            cv=cv,
            random_state=random_state,
        )
        results[meta_name] = result
        record = result.to_summary_record()
        record["meta_learner"] = meta_name
        rows.append(record)

    summary = pd.DataFrame(rows).sort_values("val_auc_mean", ascending=False).reset_index(drop=True)
    best_name = str(summary.loc[0, "meta_learner"])
    best_result = results[best_name]
    best_estimator = cast(Any, clone(meta_learners[best_name]))
    best_estimator.fit(meta_features, pd.Series(y).reset_index(drop=True))

    improvement = float(best_result.val_auc_mean - best_base_auc)
    improvement_pct = float((improvement / best_base_auc) * 100.0) if best_base_auc else 0.0

    return MetaLearnerEvaluation(
        summary=summary,
        results=results,
        best_name=best_name,
        best_estimator=best_estimator,
        best_result=best_result,
        stacking_improvement=improvement,
        stacking_improvement_pct=improvement_pct,
    )


def predict_stacking_proba(meta_learner: Any, meta_features: pd.DataFrame) -> np.ndarray:
    """Predict positive-class stacking probabilities from trained meta-learner."""
    predictions = _positive_class_probabilities(meta_learner, meta_features)
    validate_probability_predictions(predictions, expected_rows=len(meta_features))
    return predictions


def _positive_class_probabilities(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    if not hasattr(estimator, "predict_proba"):
        raise ValueError(f"Estimator {estimator.__class__.__name__} lacks predict_proba().")
    probabilities = estimator.predict_proba(X)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("predict_proba must return a two-column probability matrix.")
    return np.asarray(probabilities[:, 1], dtype=float)


def _roc_auc(y_true: pd.Series, predictions: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y_true, predictions))
