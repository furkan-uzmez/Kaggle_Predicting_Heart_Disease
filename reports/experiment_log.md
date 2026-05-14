# Experiment Log - Heart Disease Prediction Kaggle

**Project**: Playground Series S6E2
**Metric**: ROC-AUC (primary for modeling phases)
**Start Date**: May 12, 2026
**Current Best**: Not established yet

---

## Experiment 002: Preprocessing Pipeline

**Date**: May 15, 2026
**Phase**: Phase 2 - Data Preprocessing & Feature Engineering
**Task**: #4

### Configuration
- **Input files**: `playground-series-s6e2/train.csv`, `playground-series-s6e2/test.csv`
- **Target encoding**: `Absence` → 0, `Presence` → 1
- **Feature handling**: `id` dropped from model features and kept only in raw files for future submissions
- **Preprocessing**: `HealthDataPreprocessor` fit on `train_X` only, then applied to train and test
- **Scaling**: `StandardScaler` on numeric columns learned from train only
- **Categorical encoding**: `LabelEncoder` for object/category/bool columns learned from train only

### Outputs
- `src/preprocessing.py` - reusable preprocessing module
- `tests/test_preprocessing.py` - unit tests for target splitting, train-only scaling, id removal, unknown categories, missing values
- `notebooks/02_feature_engineering.ipynb` - executed Task 4 preprocessing notebook
- `data/processed/train_X_processed.csv` - 630000 rows × 13 features
- `data/processed/test_X_processed.csv` - 270000 rows × 13 features
- `data/processed/train_y.csv` - 630000 encoded target rows

### Validation
- `python -m pytest tests/test_preprocessing.py tests/test_mlflow_utils.py`: 10 passed
- `jupyter nbconvert --to notebook --execute notebooks/02_feature_engineering.ipynb --inplace`: passed
- Processed train/test columns match exactly
- Processed outputs contain no NaN values
- Processed numeric outputs contain no infinite values

### Observations
- No model was trained in Task 4, so ROC-AUC is not applicable yet.
- The preprocessing module rejects missing values and unseen categorical labels explicitly rather than failing silently.
- Task 5 should consume the processed CSV files and add domain-justified engineered features.

---

## Experiment 003: Feature Engineering

**Date**: May 15, 2026
**Phase**: Phase 2 - Data Preprocessing & Feature Engineering
**Task**: #5

### Configuration
- **Input files**: `data/processed/train_X_processed.csv`, `data/processed/test_X_processed.csv`, `data/processed/train_y.csv`
- **Feature module**: `src/features.py` with `FeatureEngineer(interaction_degree=2, polynomial_features=True)`
- **Medical ratios**: cholesterol/BP, max-HR/age, ST-depression/max-HR, BP/age, composite cardio risk index
- **Interaction terms**: 2-way products among `Age`, `Cholesterol`, `BP`, `Max HR`, and `ST depression`
- **Feature importance check**: temporary `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)`

### Outputs
- `src/features.py` - reusable deterministic feature engineering module
- `tests/test_features.py` - unit tests for ratio calculations, interactions, missing columns, zero denominators, and rationale metadata
- `notebooks/02_feature_engineering.ipynb` - executed Task 4 + Task 5 notebook
- `data/processed/train_X_engineered.csv` - 630000 rows × 28 features
- `data/processed/test_X_engineered.csv` - 270000 rows × 28 features
- `reports/engineered_feature_rationale.csv` - domain rationale for engineered features
- `reports/engineered_feature_distributions.png` - engineered ratio distributions
- `reports/feature_importance.csv` and `reports/feature_importance.png` - RandomForest importance ranking

### Validation
- `.venv/bin/python -m pytest tests/test_features.py tests/test_preprocessing.py tests/test_mlflow_utils.py`: 15 passed, 1 MLflow filesystem-backend deprecation warning
- `.venv/bin/jupyter nbconvert --to notebook --execute notebooks/02_feature_engineering.ipynb --inplace`: passed
- Engineered train/test columns match exactly
- Engineered outputs contain no NaN values
- Engineered numeric outputs contain no infinite values

### Observations
- Feature count increased from 13 processed features to 28 engineered features.
- Top RandomForest features included original clinical variables (`Thallium`, `Chest pain type`, `Number of vessels fluro`) plus engineered features (`st_hr_ratio`, `Max HR_x_ST depression`, `hr_age_ratio`).
- No tuned baseline model was trained in Task 5, so ROC-AUC remains not established yet.

---
