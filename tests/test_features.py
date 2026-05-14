"""Tests for heart disease feature engineering utilities."""

import numpy as np
import pandas as pd
import pytest

from src.features import FeatureEngineer


def _sample_features() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Age": [50.0, 60.0],
            "Sex": [1.0, 0.0],
            "Chest pain type": [2.0, 3.0],
            "BP": [120.0, 140.0],
            "Cholesterol": [240.0, 280.0],
            "FBS over 120": [0.0, 1.0],
            "EKG results": [0.0, 1.0],
            "Max HR": [150.0, 160.0],
            "Exercise angina": [1.0, 0.0],
            "ST depression": [1.5, 0.5],
            "Slope of ST": [2.0, 1.0],
            "Number of vessels fluro": [0.0, 2.0],
            "Thallium": [3.0, 7.0],
        }
    )


def test_medical_ratios_are_created_and_original_features_kept():
    features = _sample_features()
    engineered = FeatureEngineer().create_medical_ratios(features)

    expected_new = {
        "chol_bp_ratio",
        "hr_age_ratio",
        "st_hr_ratio",
        "bp_age_normalized",
        "cardio_risk_index",
    }

    assert expected_new.issubset(engineered.columns)
    assert all(col in engineered.columns for col in features.columns)
    assert engineered.shape[0] == features.shape[0]
    assert engineered.loc[0, "chol_bp_ratio"] == pytest.approx(240.0 / 121.0)
    assert engineered.loc[0, "hr_age_ratio"] == pytest.approx(150.0 / 51.0)
    assert engineered.loc[0, "cardio_risk_index"] == pytest.approx((240.0 * 120.0 * 1.0) / 151.0)


def test_interaction_terms_are_optional_and_limited_to_pairwise_products():
    features = _sample_features()

    without_interactions = FeatureEngineer(polynomial_features=False).transform(features)
    with_interactions = FeatureEngineer(polynomial_features=True).transform(features)

    assert "Age_x_Cholesterol" not in without_interactions.columns
    assert "Age_x_Cholesterol" in with_interactions.columns
    assert "Cholesterol_x_BP" in with_interactions.columns
    assert with_interactions.loc[0, "Age_x_Cholesterol"] == pytest.approx(50.0 * 240.0)


def test_transform_does_not_create_nan_or_infinite_values_with_zero_denominators():
    features = _sample_features()
    features.loc[0, "Age"] = 0.0
    features.loc[0, "BP"] = -1.0
    features.loc[0, "Max HR"] = -1.0

    engineered = FeatureEngineer(polynomial_features=True).transform(features)
    numeric_values = engineered.select_dtypes(include=[np.number]).to_numpy()

    assert not np.isnan(numeric_values).any()
    assert not np.isinf(numeric_values).any()
    assert engineered.shape[0] == features.shape[0]


def test_missing_required_columns_raise_clear_error():
    features = _sample_features().drop(columns=["Max HR"])

    with pytest.raises(ValueError, match="Missing required feature columns"):
        FeatureEngineer().transform(features)


def test_feature_rationale_documents_domain_features_and_interactions():
    rationale = FeatureEngineer(polynomial_features=True).get_feature_rationale()

    assert {"feature", "rationale"}.issubset(rationale.columns)
    assert "chol_bp_ratio" in set(rationale["feature"])
    assert "<feature_a>_x_<feature_b>" in set(rationale["feature"])
