"""Submission generation and validation utilities for Kaggle heart disease predictions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

ID_COLUMN = "id"
TARGET_COLUMN = "Heart Disease"


@dataclass(frozen=True)
class SubmissionValidationResult:
    """Validation summary for a generated submission file."""

    row_count: int
    column_order: tuple[str, ...]
    ids_match_test: bool
    probabilities_min: float
    probabilities_max: float
    probabilities_mean: float
    output_path: str | None = None

    def to_record(self, candidate: str) -> dict[str, object]:
        """Return a flat record suitable for CSV tracking."""
        return {
            "candidate": candidate,
            "row_count": self.row_count,
            "column_order": ",".join(self.column_order),
            "ids_match_test": self.ids_match_test,
            "probabilities_min": self.probabilities_min,
            "probabilities_max": self.probabilities_max,
            "probabilities_mean": self.probabilities_mean,
            "output_path": self.output_path or "",
        }


class SubmissionGenerator:
    """Generate, blend, and validate Kaggle submission files."""

    def __init__(
        self,
        *,
        id_column: str = ID_COLUMN,
        target_column: str = TARGET_COLUMN,
    ) -> None:
        self.id_column = id_column
        self.target_column = target_column

    def generate_submission(
        self,
        predictions: Sequence[float] | np.ndarray | pd.Series,
        test_ids: Sequence[int] | np.ndarray | pd.Series,
        output_path: str | Path,
    ) -> pd.DataFrame:
        """Create and save a two-column Kaggle submission.

        Args:
            predictions: Positive-class probabilities in test row order.
            test_ids: Test IDs in the exact order used by ``test.csv``.
            output_path: Destination CSV path. Parent directories are created.

        Returns:
            Submission DataFrame with ``id`` and ``Heart Disease`` columns.

        Raises:
            ValueError: If lengths differ or probabilities are invalid.
        """
        prediction_array = self._as_probability_array(predictions)
        id_series = pd.Series(test_ids, name=self.id_column).reset_index(drop=True)
        if len(prediction_array) != len(id_series):
            raise ValueError(
                f"Expected {len(id_series)} predictions for test IDs, got {len(prediction_array)}."
            )

        submission = pd.DataFrame(
            {
                self.id_column: id_series,
                self.target_column: prediction_array,
            }
        )
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        submission.to_csv(output, index=False)
        return submission

    def validate_submission(
        self,
        submission: pd.DataFrame | str | Path,
        sample_submission_path: str | Path,
        *,
        test_ids: Sequence[int] | np.ndarray | pd.Series | None = None,
        output_path: str | Path | None = None,
    ) -> SubmissionValidationResult:
        """Validate submission shape, columns, IDs, and probability values.

        Args:
            submission: Submission DataFrame or CSV path.
            sample_submission_path: Kaggle sample submission CSV path.
            test_ids: Optional exact test ID sequence. When supplied, ID order must match.
            output_path: Optional path to include in the returned validation record.

        Returns:
            Structured validation summary.

        Raises:
            ValueError: If any required validation check fails.
        """
        submission_df = self._load_frame(submission)
        sample = pd.read_csv(sample_submission_path)

        expected_columns = [self.id_column, self.target_column]
        if list(sample.columns) != expected_columns:
            raise ValueError(f"Unexpected sample columns: {list(sample.columns)}")
        if list(submission_df.columns) != expected_columns:
            raise ValueError(
                f"Submission columns must be {expected_columns}, got {list(submission_df.columns)}."
            )
        if len(submission_df) != len(sample):
            raise ValueError(
                f"Row count mismatch: submission={len(submission_df)} sample={len(sample)}."
            )
        if bool(submission_df.isna().to_numpy().any()):
            raise ValueError("Submission contains missing values.")
        if bool(submission_df[self.id_column].duplicated().to_numpy().any()):
            raise ValueError("Submission contains duplicate IDs.")

        if test_ids is not None:
            expected_ids = pd.Series(test_ids).reset_index(drop=True)
        else:
            expected_ids = sample[self.id_column].reset_index(drop=True)
        actual_ids = submission_df[self.id_column].reset_index(drop=True)
        ids_match = actual_ids.equals(expected_ids)
        if not ids_match:
            raise ValueError("Submission IDs do not match the expected test/sample order.")

        probabilities = self._as_probability_array(submission_df[self.target_column].to_numpy())
        return SubmissionValidationResult(
            row_count=len(submission_df),
            column_order=tuple(submission_df.columns),
            ids_match_test=ids_match,
            probabilities_min=float(probabilities.min()),
            probabilities_max=float(probabilities.max()),
            probabilities_mean=float(probabilities.mean()),
            output_path=str(output_path) if output_path is not None else None,
        )

    def blend_predictions(
        self,
        prediction_sets: Mapping[str, Sequence[float] | np.ndarray | pd.Series],
        *,
        weights: Mapping[str, float] | None = None,
    ) -> np.ndarray:
        """Create a weighted average from aligned probability vectors."""
        if not prediction_sets:
            raise ValueError("At least one prediction set is required for blending.")

        names = list(prediction_sets)
        arrays = {name: self._as_probability_array(prediction_sets[name]) for name in names}
        expected_rows = len(arrays[names[0]])
        for name, values in arrays.items():
            if len(values) != expected_rows:
                raise ValueError(
                    f"Prediction set {name!r} has {len(values)} rows; expected {expected_rows}."
                )

        if weights is None:
            normalized_weights = {name: 1.0 / len(names) for name in names}
        else:
            missing = set(names) - set(weights)
            extra = set(weights) - set(names)
            if missing or extra:
                raise ValueError(f"Weight keys must match prediction names. Missing={missing}, extra={extra}.")
            total_weight = float(sum(weights.values()))
            if total_weight <= 0.0:
                raise ValueError("Prediction weights must sum to a positive value.")
            normalized_weights = {name: float(weights[name]) / total_weight for name in names}

        blended = np.zeros(expected_rows, dtype=float)
        for name in names:
            blended += normalized_weights[name] * arrays[name]
        return np.clip(blended, 0.0, 1.0)

    def _as_probability_array(
        self,
        predictions: Sequence[float] | np.ndarray | pd.Series,
    ) -> np.ndarray:
        probabilities = np.asarray(predictions, dtype=float).reshape(-1)
        if probabilities.size == 0:
            raise ValueError("Predictions must not be empty.")
        if np.isnan(probabilities).any() or np.isinf(probabilities).any():
            raise ValueError("Predictions contain NaN or infinite values.")
        if ((probabilities < 0.0) | (probabilities > 1.0)).any():
            raise ValueError("Predictions must be probabilities in the [0, 1] range.")
        return probabilities

    @staticmethod
    def _load_frame(frame_or_path: pd.DataFrame | str | Path) -> pd.DataFrame:
        if isinstance(frame_or_path, pd.DataFrame):
            return frame_or_path.copy()
        return pd.read_csv(frame_or_path)
