"""Cross-validation, metric, and plotting utilities for model evaluation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

RANDOM_STATE = 42


@dataclass(frozen=True)
class FoldMetric:
    """Metrics captured for one cross-validation fold."""

    fold: int
    train_auc: float
    val_auc: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    train_size: int
    val_size: int


@dataclass(frozen=True)
class CVEvaluationResult:
    """Cross-validation result with fold metrics and OOF predictions."""

    model_name: str
    fold_metrics: list[FoldMetric]
    oof_predictions: np.ndarray
    train_auc_mean: float
    train_auc_std: float
    val_auc_mean: float
    val_auc_std: float
    auc_ci95_low: float
    auc_ci95_high: float
    overfit_gap: float
    feature_count: int
    n_splits: int
    time_seconds: float

    def to_summary_record(self) -> dict[str, float | int | str]:
        """Return one flat row suitable for CSV and experiment logs."""
        return {
            "model_name": self.model_name,
            "train_auc_mean": self.train_auc_mean,
            "train_auc_std": self.train_auc_std,
            "val_auc_mean": self.val_auc_mean,
            "val_auc_std": self.val_auc_std,
            "auc_ci95_low": self.auc_ci95_low,
            "auc_ci95_high": self.auc_ci95_high,
            "overfit_gap": self.overfit_gap,
            "feature_count": self.feature_count,
            "cv_folds": self.n_splits,
            "time_seconds": self.time_seconds,
        }


def get_stratified_cv(
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> StratifiedKFold:
    """Create the project-standard stratified CV splitter."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def validate_probability_predictions(predictions: np.ndarray, expected_rows: int) -> None:
    """Validate shape, finite values, and [0, 1] probability range."""
    if len(predictions) != expected_rows:
        raise ValueError(f"Expected {expected_rows} predictions, got {len(predictions)}.")
    if np.isnan(predictions).any() or np.isinf(predictions).any():
        raise ValueError("Predictions contain NaN or infinite values.")
    if ((predictions < 0.0) | (predictions > 1.0)).any():
        raise ValueError("Predictions are outside the valid probability range [0, 1].")


def evaluate_model_cv(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    *,
    cv: int = 5,
    random_state: int = RANDOM_STATE,
    n_jobs: int | None = None,
) -> CVEvaluationResult:
    """Evaluate an estimator with stratified K-fold CV.

    The implementation fits only on each training fold, scores validation fold
    probabilities, and keeps out-of-fold predictions for ROC plotting.
    `n_jobs` is accepted for compatibility with notebook callers; estimator-level
    parallelism is configured in the model registry.
    """
    del n_jobs
    if X.empty:
        raise ValueError("X must contain at least one row and one feature.")
    y_series = pd.Series(y).reset_index(drop=True)
    X_frame = X.reset_index(drop=True)
    splitter = get_stratified_cv(n_splits=cv, random_state=random_state)
    model_name = model.__class__.__name__
    oof_predictions = np.zeros(len(y_series), dtype=float)
    fold_metrics: list[FoldMetric] = []
    start_time = time.time()

    for fold, (train_idx, val_idx) in enumerate(splitter.split(X_frame, y_series), start=1):
        X_train = X_frame.iloc[train_idx]
        X_val = X_frame.iloc[val_idx]
        y_train = y_series.iloc[train_idx]
        y_val = y_series.iloc[val_idx]

        estimator = clone(model)
        estimator.fit(X_train, y_train)
        train_pred = _positive_class_probabilities(estimator, X_train)
        val_pred = _positive_class_probabilities(estimator, X_val)
        validate_probability_predictions(val_pred, expected_rows=len(val_idx))
        oof_predictions[val_idx] = val_pred
        val_label = (val_pred >= 0.5).astype(int)

        fold_metrics.append(
            FoldMetric(
                fold=fold,
                train_auc=float(roc_auc_score(y_train, train_pred)),
                val_auc=float(roc_auc_score(y_val, val_pred)),
                accuracy=float(accuracy_score(y_val, val_label)),
                precision=float(precision_score(y_val, val_label, zero_division=0)),
                recall=float(recall_score(y_val, val_label, zero_division=0)),
                f1=float(f1_score(y_val, val_label, zero_division=0)),
                train_size=len(train_idx),
                val_size=len(val_idx),
            )
        )

    validate_probability_predictions(oof_predictions, expected_rows=len(y_series))
    train_auc_scores = np.array([metric.train_auc for metric in fold_metrics])
    val_auc_scores = np.array([metric.val_auc for metric in fold_metrics])
    ci_margin = 1.96 * float(val_auc_scores.std(ddof=0)) / np.sqrt(len(val_auc_scores))
    train_auc_mean = float(train_auc_scores.mean())
    val_auc_mean = float(val_auc_scores.mean())

    return CVEvaluationResult(
        model_name=model_name,
        fold_metrics=fold_metrics,
        oof_predictions=oof_predictions,
        train_auc_mean=train_auc_mean,
        train_auc_std=float(train_auc_scores.std(ddof=0)),
        val_auc_mean=val_auc_mean,
        val_auc_std=float(val_auc_scores.std(ddof=0)),
        auc_ci95_low=float(val_auc_mean - ci_margin),
        auc_ci95_high=float(val_auc_mean + ci_margin),
        overfit_gap=float(train_auc_mean - val_auc_mean),
        feature_count=int(X_frame.shape[1]),
        n_splits=cv,
        time_seconds=float(time.time() - start_time),
    )


def build_cv_summary(results: Iterable[CVEvaluationResult]) -> pd.DataFrame:
    """Build a model comparison table from CV results."""
    summary = pd.DataFrame([result.to_summary_record() for result in results])
    if summary.empty:
        return summary
    return summary.sort_values("val_auc_mean", ascending=False).reset_index(drop=True)


def fold_metrics_frame(result: CVEvaluationResult) -> pd.DataFrame:
    """Return per-fold metrics for a single model."""
    return pd.DataFrame([metric.__dict__ for metric in result.fold_metrics])


def print_cv_results(result: CVEvaluationResult) -> tuple[float, float]:
    """Print project-standard train/validation ROC-AUC summary."""
    fold_scores = [f"{metric.val_auc:.4f}" for metric in result.fold_metrics]
    print(f"\n{result.model_name} ROC-AUC")
    print(f"  Train: {result.train_auc_mean:.4f} (+/- {result.train_auc_std:.4f})")
    print(f"  Val:   {result.val_auc_mean:.4f} (+/- {result.val_auc_std:.4f})")
    print(f"  95% CI: [{result.auc_ci95_low:.4f}, {result.auc_ci95_high:.4f}]")
    print(f"  Overfit gap: {result.overfit_gap:.4f}")
    print(f"  All folds: {fold_scores}")
    return result.val_auc_mean, result.val_auc_std


def plot_roc_curve(
    y_true: pd.Series | np.ndarray,
    y_pred_proba: np.ndarray,
    *,
    title: str = "ROC Curve",
    output_path: str | Path | None = None,
) -> float:
    """Plot and optionally save a ROC curve from probability predictions."""
    validate_probability_predictions(np.asarray(y_pred_proba), expected_rows=len(y_true))
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = float(roc_auc_score(y_true, y_pred_proba))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f"ROC Curve (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if output_path is not None:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return auc


def confusion_matrix_frame(
    y_true: pd.Series | np.ndarray,
    y_pred_proba: np.ndarray,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Return a labeled confusion matrix at the given threshold."""
    labels = (np.asarray(y_pred_proba) >= threshold).astype(int)
    matrix = confusion_matrix(y_true, labels, labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=["actual_0", "actual_1"],
        columns=["pred_0", "pred_1"],
    )


def _positive_class_probabilities(estimator: Any, X: pd.DataFrame) -> np.ndarray:
    if not hasattr(estimator, "predict_proba"):
        raise ValueError(f"Estimator {estimator.__class__.__name__} lacks predict_proba().")
    probabilities = estimator.predict_proba(X)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        raise ValueError("predict_proba must return a two-column probability matrix.")
    return np.asarray(probabilities[:, 1], dtype=float)
