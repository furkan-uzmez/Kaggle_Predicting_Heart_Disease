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
