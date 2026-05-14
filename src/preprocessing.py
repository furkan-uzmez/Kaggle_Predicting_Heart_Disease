"""Train-only preprocessing utilities for heart disease tabular data."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

DEFAULT_TARGET_MAP: dict[str, int] = {"Absence": 0, "Presence": 1}


@dataclass
class HealthDataPreprocessor:
    """Leakage-safe preprocessing pipeline for the heart disease dataset.

    The preprocessor learns categorical encodings and scaling parameters only
    from the training features passed to :meth:`fit`. The `id` and target
    columns are excluded from model features when they are present.
    """

    target_col: str = "Heart Disease"
    id_col: str = "id"
    scale_numeric: bool = True
    categorical_cols: list[str] = field(default_factory=list, init=False)
    numeric_cols: list[str] = field(default_factory=list, init=False)
    feature_names_: list[str] = field(default_factory=list, init=False)
    label_encoders: dict[str, LabelEncoder] = field(default_factory=dict, init=False)
    scaler: StandardScaler | None = field(default=None, init=False)

    def fit(self, X: pd.DataFrame) -> "HealthDataPreprocessor":
        """Fit encoders and scaler on training features only.

        Args:
            X: Training dataframe. May include `id` or target columns; both are
                dropped before fitting feature transformations.

        Returns:
            The fitted preprocessor.
        """
        features = self._select_features(X)
        self._validate_input_frame(features, frame_name="X")

        self.feature_names_ = list(features.columns)
        self.categorical_cols = list(
            features.select_dtypes(include=["object", "category", "bool"]).columns
        )
        self.numeric_cols = list(features.select_dtypes(include=[np.number]).columns)
        self.label_encoders = {}

        for col in self.categorical_cols:
            encoder = LabelEncoder()
            encoder.fit(features[col].astype(str))
            self.label_encoders[col] = encoder

        self.scaler = None
        if self.scale_numeric and self.numeric_cols:
            self.scaler = StandardScaler()
            self.scaler.fit(features[self.numeric_cols])

        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted preprocessing to a dataframe.

        Args:
            X: Dataframe with the same model feature columns seen during fit.
                Extra `id` or target columns are ignored.

        Returns:
            Preprocessed dataframe with deterministic column order.

        Raises:
            ValueError: If required columns are missing, unknown categories are
                found, or preprocessing creates NaN/inf values.
        """
        if not self.feature_names_:
            raise ValueError("HealthDataPreprocessor must be fitted before transform.")
        features = self._select_features(X)
        missing = [col for col in self.feature_names_ if col not in features.columns]
        if missing:
            raise ValueError(f"Missing feature columns for preprocessing: {missing}")

        transformed = features.loc[:, self.feature_names_].copy()
        self._validate_input_frame(transformed, frame_name="X")

        for col, encoder in self.label_encoders.items():
            values = transformed[col].astype(str)
            unknown = sorted(set(values.unique()) - set(encoder.classes_))
            if unknown:
                raise ValueError(f"Unknown categories in column '{col}': {unknown}")
            transformed[col] = encoder.transform(values)

        if self.scale_numeric and self.numeric_cols:
            if self.scaler is None:
                raise ValueError("Numeric scaling requested but scaler is not fitted.")
            transformed.loc[:, self.numeric_cols] = self.scaler.transform(
                transformed[self.numeric_cols]
            )

        self._validate_processed_frame(transformed)
        return transformed

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data and return transformed training features."""
        return self.fit(X).transform(X)

    def _select_features(self, df: pd.DataFrame) -> pd.DataFrame:
        drop_cols = [col for col in (self.id_col, self.target_col) if col in df.columns]
        return df.drop(columns=drop_cols)

    @staticmethod
    def _validate_input_frame(df: pd.DataFrame, frame_name: str) -> None:
        if df.empty:
            raise ValueError(f"{frame_name} must contain at least one row and one column.")
        if df.isna().any().any():
            missing_cols = df.columns[df.isna().any()].tolist()
            raise ValueError(f"{frame_name} contains missing values in columns: {missing_cols}")

    @staticmethod
    def _validate_processed_frame(df: pd.DataFrame) -> None:
        numeric = df.select_dtypes(include=[np.number])
        if numeric.isna().any().any():
            missing_cols = numeric.columns[numeric.isna().any()].tolist()
            raise ValueError(f"Processed data contains NaN values: {missing_cols}")
        if np.isinf(numeric.to_numpy()).any():
            raise ValueError("Processed data contains infinite values.")


def split_features_target(
    train_df: pd.DataFrame,
    *,
    target_col: str = "Heart Disease",
    id_col: str = "id",
    target_map: Mapping[str, int] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split raw training dataframe into model features and encoded target.

    Args:
        train_df: Raw training dataframe containing id, features, and target.
        target_col: Name of the target column.
        id_col: Name of the identifier column to drop from model features.
        target_map: Mapping from target labels to integers. Defaults to the
            competition's Absence/Presence mapping.

    Returns:
        A tuple of `(X, y)` where `X` excludes id and target, and `y` is integer
        encoded.
    """
    mapping = dict(target_map or DEFAULT_TARGET_MAP)
    required = [target_col]
    missing = [col for col in required if col not in train_df.columns]
    if missing:
        raise ValueError(f"Training dataframe missing required columns: {missing}")

    y = train_df[target_col].map(mapping)
    if y.isna().any():
        unknown = sorted(set(train_df[target_col].dropna().unique()) - set(mapping))
        raise ValueError(f"Unknown target labels in '{target_col}': {unknown}")

    drop_cols: Sequence[str] = [col for col in (id_col, target_col) if col in train_df.columns]
    X = train_df.drop(columns=list(drop_cols))
    return X, y.astype(int)


def split_test_features(test_df: pd.DataFrame, *, id_col: str = "id") -> pd.DataFrame:
    """Return test features with the submission id column removed."""
    return test_df.drop(columns=[id_col]) if id_col in test_df.columns else test_df.copy()
