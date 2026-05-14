"""Feature engineering utilities for heart disease tabular data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

MEDICAL_RATIO_RATIONALE: dict[str, str] = {
    "chol_bp_ratio": "Cholesterol relative to blood pressure as a cardiovascular stress signal.",
    "hr_age_ratio": "Maximum heart rate relative to age as an age-aware fitness signal.",
    "st_hr_ratio": "ST depression normalized by maximum heart rate as an exercise-response signal.",
    "bp_age_normalized": "Blood pressure relative to age as an age-adjusted pressure signal.",
    "cardio_risk_index": "Composite cholesterol, blood pressure, and exercise-angina signal normalized by heart-rate capacity.",
}


@dataclass
class FeatureEngineer:
    """Generate domain-specific heart disease features.

    The transformer keeps original features and appends medical ratios plus,
    optionally, pairwise interaction terms among clinically relevant numeric
    features. It does not learn statistics from the data, so the same instance
    can be applied consistently to train and test features without leakage.
    """

    interaction_degree: int = 2
    polynomial_features: bool = False
    denominator_offset: float = 1.0
    epsilon: float = 1e-6
    key_numeric_cols: list[str] = field(
        default_factory=lambda: ["Age", "Cholesterol", "BP", "Max HR", "ST depression"]
    )

    required_medical_cols: tuple[str, ...] = (
        "Age",
        "BP",
        "Cholesterol",
        "Max HR",
        "ST depression",
        "Exercise angina",
    )

    def create_medical_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create clinically motivated ratio and composite features.

        Args:
            df: Feature dataframe containing the required heart-disease columns.

        Returns:
            Copy of `df` with five medical-domain features appended.

        Raises:
            ValueError: If required input columns are missing or generated
                features contain NaN/inf values.
        """
        self._validate_required_columns(df, self.required_medical_cols)
        X = df.copy()

        X["chol_bp_ratio"] = self._safe_divide(
            X["Cholesterol"], X["BP"] + self.denominator_offset
        )
        X["hr_age_ratio"] = self._safe_divide(
            X["Max HR"], X["Age"] + self.denominator_offset
        )
        X["st_hr_ratio"] = self._safe_divide(
            X["ST depression"], X["Max HR"] + self.denominator_offset
        )
        X["bp_age_normalized"] = self._safe_divide(X["BP"], X["Age"])
        X["cardio_risk_index"] = self._safe_divide(
            X["Cholesterol"] * X["BP"] * X["Exercise angina"],
            X["Max HR"] + self.denominator_offset,
        )

        self._validate_processed_frame(X)
        return X

    def create_polynomial_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Append pairwise interaction terms for key numeric features.

        Polynomial interactions are optional and limited to 2-way products to
        avoid speculative feature explosion.
        """
        if not self.polynomial_features:
            return df.copy()
        if self.interaction_degree < 2:
            return df.copy()

        available_cols = [col for col in self.key_numeric_cols if col in df.columns]
        if len(available_cols) < 2:
            raise ValueError("At least two key numeric columns are required for interactions.")

        X = df.copy()
        for idx, col1 in enumerate(available_cols):
            for col2 in available_cols[idx + 1 :]:
                X[f"{col1}_x_{col2}"] = X[col1] * X[col2]

        self._validate_processed_frame(X)
        return X

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all configured feature engineering steps."""
        X = self.create_medical_ratios(df)
        X = self.create_polynomial_features(X)
        self._validate_processed_frame(X)
        return X

    def get_feature_rationale(self) -> pd.DataFrame:
        """Return documentation for engineered medical features."""
        records = [
            {"feature": feature, "rationale": rationale}
            for feature, rationale in MEDICAL_RATIO_RATIONALE.items()
        ]
        if self.polynomial_features and self.interaction_degree >= 2:
            records.append(
                {
                    "feature": "<feature_a>_x_<feature_b>",
                    "rationale": "Pairwise interaction between clinically related numeric features.",
                }
            )
        return pd.DataFrame(records)

    def _safe_divide(self, numerator: Any, denominator: Any) -> pd.Series:
        numerator_series = pd.Series(numerator, copy=False).astype(float)
        stable_denominator = pd.Series(denominator, copy=True).astype(float)
        near_zero = stable_denominator.abs() < self.epsilon
        stable_denominator.loc[near_zero] = np.where(
            stable_denominator.loc[near_zero] < 0, -self.epsilon, self.epsilon
        )
        return numerator_series / stable_denominator

    @staticmethod
    def _validate_required_columns(df: pd.DataFrame, required_cols: tuple[str, ...]) -> None:
        missing = [col for col in required_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

    @staticmethod
    def _validate_processed_frame(df: pd.DataFrame) -> None:
        numeric = df.select_dtypes(include=[np.number])
        has_nan = bool(numeric.isna().to_numpy().any())
        if has_nan:
            missing_cols = numeric.columns[numeric.isna().any()].tolist()
            raise ValueError(f"Engineered data contains NaN values: {missing_cols}")
        has_inf = bool(np.isinf(numeric.to_numpy()).any())
        if has_inf:
            raise ValueError("Engineered data contains infinite values.")
