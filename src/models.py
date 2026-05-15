"""Baseline model registry for heart disease prediction experiments."""

from __future__ import annotations

from collections import OrderedDict

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42


class ModelRegistry:
    """Factory for reproducible model configurations used by notebooks."""

    @staticmethod
    def get_baseline_models(random_state: int = RANDOM_STATE) -> OrderedDict[str, object]:
        """Return baseline classifiers in the project-standard order.

        Args:
            random_state: Seed applied to every estimator that accepts it.

        Returns:
            Ordered mapping of baseline model names to sklearn estimators.
        """
        return OrderedDict(
            {
                "LogisticRegression": LogisticRegression(
                    max_iter=1000,
                    random_state=random_state,
                    n_jobs=-1,
                    solver="lbfgs",
                    class_weight="balanced",
                ),
                "DecisionTree": DecisionTreeClassifier(
                    max_depth=8,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    random_state=random_state,
                    class_weight="balanced",
                ),
                "RandomForest": RandomForestClassifier(
                    n_estimators=200,
                    max_depth=10,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    random_state=random_state,
                    n_jobs=-1,
                    class_weight="balanced_subsample",
                ),
            }
        )

    @staticmethod
    def get_advanced_models(random_state: int = RANDOM_STATE) -> OrderedDict[str, object]:
        """Return untuned advanced model defaults for later ensemble tasks."""
        try:
            import lightgbm as lgb
            import xgboost as xgb
        except ImportError as exc:
            raise ImportError("XGBoost and LightGBM are required for advanced models.") from exc

        return OrderedDict(
            {
                "XGBoost": xgb.XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    n_jobs=-1,
                    eval_metric="auc",
                ),
                "LightGBM": lgb.LGBMClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.05,
                    num_leaves=31,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=random_state,
                    n_jobs=-1,
                ),
            }
        )
