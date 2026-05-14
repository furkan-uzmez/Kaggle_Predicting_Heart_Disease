"""Tests for the heart disease preprocessing pipeline."""

import numpy as np
import pandas as pd
import pytest

from src.preprocessing import HealthDataPreprocessor, split_features_target, split_test_features


def test_split_features_target_drops_id_and_encodes_target():
    train = pd.DataFrame(
        {
            "id": [10, 11],
            "Age": [45, 62],
            "Heart Disease": ["Absence", "Presence"],
        }
    )

    X, y = split_features_target(train)

    assert list(X.columns) == ["Age"]
    assert y.tolist() == [0, 1]


def test_transform_uses_train_fitted_scaler_not_test_statistics():
    train = pd.DataFrame(
        {
            "Age": [40.0, 50.0, 60.0],
            "Chest pain type": ["A", "B", "A"],
        }
    )
    test = pd.DataFrame(
        {
            "Age": [100.0, 110.0],
            "Chest pain type": ["A", "B"],
        }
    )

    preprocessor = HealthDataPreprocessor().fit(train)
    train_processed = preprocessor.transform(train)
    test_processed = preprocessor.transform(test)

    assert np.isclose(train_processed["Age"].mean(), 0.0)
    assert not np.isclose(test_processed["Age"].mean(), 0.0)
    assert list(train_processed.columns) == ["Age", "Chest pain type"]


def test_transform_drops_id_and_preserves_fit_column_order():
    train = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "Age": [40.0, 50.0, 60.0],
            "BP": [120.0, 130.0, 140.0],
            "Heart Disease": ["Absence", "Presence", "Absence"],
        }
    )
    test = pd.DataFrame({"id": [4], "BP": [150.0], "Age": [70.0]})

    X, _ = split_features_target(train)
    processed = HealthDataPreprocessor().fit(X).transform(test)

    assert list(processed.columns) == ["Age", "BP"]
    assert "id" not in processed.columns


def test_unknown_category_raises_clear_error():
    train = pd.DataFrame({"Chest pain type": ["A", "B", "A"], "Age": [1, 2, 3]})
    test = pd.DataFrame({"Chest pain type": ["C"], "Age": [4]})

    preprocessor = HealthDataPreprocessor().fit(train)

    with pytest.raises(ValueError, match="Unknown categories"):
        preprocessor.transform(test)


def test_missing_values_are_rejected_before_fit():
    train = pd.DataFrame({"Age": [40.0, np.nan], "BP": [120.0, 130.0]})

    with pytest.raises(ValueError, match="missing values"):
        HealthDataPreprocessor().fit(train)


def test_split_test_features_removes_id_only():
    test = pd.DataFrame({"id": [1], "Age": [44], "BP": [120]})

    X = split_test_features(test)

    assert list(X.columns) == ["Age", "BP"]
