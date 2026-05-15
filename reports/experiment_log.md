# Experiment Log - Heart Disease Prediction Kaggle

**Project**: Playground Series S6E2
**Metric**: ROC-AUC (primary for modeling phases)
**Start Date**: May 12, 2026
**Current Best**: RandomForestClassifier baseline — CV ROC-AUC 0.9523 ± 0.0004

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

------

## Experiment 004: Baseline Models

**Date**: May 15, 2026
**Phase**: Phase 3 - Baseline Models
**Task**: #6

### Configuration
- **Input files**: `data/processed/train_X_processed.csv`, `data/processed/train_y.csv`
- **Training rows / features**: 630000 rows × 13 processed features
- **Models**: Logistic Regression, Decision Tree, Random Forest
- **CV Strategy**: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Primary metric**: ROC-AUC; train and validation AUC tracked for overfitting detection
- **Experiment tracking**: MLflow experiment `baseline-models` under `./mlruns`

### Results

| Model | Train AUC | Val AUC | 95% CI | Overfit Gap | Time (s) | Status |
|-------|-----------|---------|--------|-------------|----------|--------|
| RandomForestClassifier | 0.9541 ± 0.0001 | 0.9523 ± 0.0004 | [0.9519, 0.9526] | 0.0018 | 63.3 | ✓ Best baseline |
| LogisticRegression | 0.9505 ± 0.0001 | 0.9505 ± 0.0003 | [0.9502, 0.9508] | 0.0000 | 3.1 | ✓ Strong linear baseline |
| DecisionTreeClassifier | 0.9479 ± 0.0001 | 0.9468 ± 0.0004 | [0.9465, 0.9472] | 0.0010 | 5.7 | ✓ Nonlinear baseline |

### Validation Gates
- Baseline models achieve AUC ≥ 0.65: passed (lowest CV ROC-AUC 0.9468)
- Consistent CV strategy: passed (all models 5-fold stratified CV, random_state=42)
- Train/validation gap < 0.10: passed (max gap 0.0018)
- Metrics recorded in experiment log and `reports/baseline_results.csv`: passed

### Outputs
- `src/models.py` - baseline and advanced model registry
- `src/validation.py` - stratified CV, OOF probability validation, ROC/confusion-matrix helpers
- `tests/test_models_validation.py` - unit/integration tests for registry and CV utilities
- `notebooks/03_baseline_models.ipynb` - executed baseline training notebook
- `reports/baseline_results.csv` - model-level CV metrics
- `reports/baseline_fold_metrics.csv` - fold-level metrics
- `reports/roc_LogisticRegression.png`, `reports/roc_DecisionTree.png`, `reports/roc_RandomForest.png` - OOF ROC curves
- `reports/confusion_matrix_LogisticRegression.csv`, `reports/confusion_matrix_DecisionTree.csv`, `reports/confusion_matrix_RandomForest.csv` - OOF confusion matrices at threshold 0.5

### Observations
- Random Forest is the current best baseline by validation ROC-AUC (0.9523 ± 0.0004).
- All three baselines generalize with very small train/validation gaps; no overfitting gate failure was observed.
- Logistic Regression is very close to the tree baselines, indicating the processed feature space already contains strong linear signal.

### Experiment 007: Advanced Ensemble Models (Task 7)

**Timestamp**: 2026-05-15T09:32:49+03:00
**Notebook**: `notebooks/04_ensemble_experiments.ipynb`
**Models**: XGBoost, LightGBM, CatBoost, soft-voting ensemble
**Validation**: Stratified 3-fold CV, ROC-AUC primary metric, seed 42
**Fast Mode**: True
**Smoke Sample Rows**: 2000

**Best CV Result**: `baseline_CatBoost` — ROC-AUC `0.94626 ± 0.01143`

**Artifacts**:
- `reports/baseline_advanced_cv_summary.csv`
- `reports/ensemble_tuning_results.json`
- `reports/tuned_advanced_cv_summary.csv`
- `reports/ensemble_advanced_cv_summary.csv`
- `reports/ensemble_experiment_summary.csv`
- `reports/task7_ensemble_submission_probabilities.csv`

**Telemetry**: CPU, RAM, disk, process memory, and training duration logged to MLflow experiment `task_7_advanced_ensemble_models`.



### Experiment 008: Stacking Meta-Learner (Task 8)

**Timestamp**: 2026-05-15T09:45:32+03:00
**Notebook**: `notebooks/05_stacking_meta_learner.ipynb`
**Base Learners**: XGBoost, LightGBM, CatBoost, RandomForest
**Meta-Learners Tested**: LogisticRegression, XGBoost, RandomForest
**Validation**: Stratified 3-fold CV, ROC-AUC primary metric, seed 42
**Fast Mode**: True
**Smoke Sample Rows**: 2000

**Best Base OOF Result**: `CatBoost` — ROC-AUC `0.94600`
**Best Meta-Learner**: `LogisticRegression` — CV ROC-AUC `0.94545 ± 0.01335`
**Stacking Improvement vs Best Base**: `-0.00055` (`-0.058%`)

**Artifacts**:
- `reports/stacking_base_oof_auc.csv`
- `reports/stacking_base_correlation.csv`
- `reports/stacking_meta_learner_summary.csv`
- `reports/stacking_comparison.png`
- `reports/task8_stacking_test_probabilities.csv`

**Telemetry**: CPU, RAM, disk, process memory, and duration metrics logged to MLflow experiment `task_8_stacking_meta_learner`.



### Experiment 009: Submission Generation (Task 9)

**Timestamp**: 2026-05-15T10:24:17+03:00
**Notebook**: `notebooks/06_submission_generation.ipynb`
**Source artifacts**: `reports/task7_ensemble_submission_probabilities.csv`, `reports/task8_stacking_test_probabilities.csv`
**Candidates generated**: advanced ensemble smoke, stacking smoke, 50/50 blend of advanced + stacking smoke

**Validation**:
- Row count: 270000 for each candidate
- Column order: `id`, `Heart Disease`
- ID order: matches `playground-series-s6e2/test.csv` exactly for each candidate
- Probability range: all candidates within `[0, 1]`
- Missing values: none detected by `SubmissionGenerator.validate_submission`

**Artifacts**:
- `src/submission.py`
- `tests/test_submission.py`
- `notebooks/06_submission_generation.ipynb`
- `data/submissions/submission_advanced_ensemble_smoke_20260515_102828.csv`
- `data/submissions/submission_stacking_smoke_20260515_102828.csv`
- `data/submissions/submission_blend_advanced_stacking_smoke_20260515_102828.csv`
- `reports/submission_validation_summary.csv`
- `reports/submission_validation_summary_20260515_102828.csv`
- `reports/submission_generation_metadata_20260515_102828.json`

**Verification**:
- `.venv/bin/python -m pytest tests/test_submission.py`: 5 passed
- `.venv/bin/jupyter nbconvert --to notebook --execute notebooks/06_submission_generation.ipynb --inplace`: passed

**Caveat**: Task 9 candidates are produced from Task 7/8 smoke artifacts. Full-data Task 7/8 rerun is still recommended before final leaderboard upload.


### Experiment 007: Advanced Ensemble Models (Task 7)

**Timestamp**: 2026-05-15T11:38:53+03:00
**Notebook**: `notebooks/04_ensemble_experiments.ipynb`
**Models**: XGBoost, LightGBM, CatBoost, soft-voting ensemble
**Validation**: Stratified 5-fold CV, ROC-AUC primary metric, seed 42
**Fast Mode**: False
**Smoke Sample Rows**: N/A

**Best CV Result**: `ensemble_SoftVoting_XGB_LGB_CB` — ROC-AUC `0.95521 ± 0.00042`

**Artifacts**:
- `reports/baseline_advanced_cv_summary.csv`
- `reports/ensemble_tuning_results.json`
- `reports/tuned_advanced_cv_summary.csv`
- `reports/ensemble_advanced_cv_summary.csv`
- `reports/ensemble_experiment_summary.csv`
- `reports/task7_ensemble_submission_probabilities.csv`

**Telemetry**: CPU, RAM, disk, process memory, and training duration logged to MLflow experiment `task_7_advanced_ensemble_models`.


### Submission 007: Task 7 Full-Data Ensemble Submission

**Timestamp**: 2026-05-15T12:14:08+03:00
**Source predictions**: `reports/task7_ensemble_submission_probabilities.csv`
**Output**: `data/submissions/submission_task7_full_data_ensemble_20260515_121408.csv`
**Validation summary**: `reports/task7_full_data_submission_validation.csv`
**Method**: Task 7 full-data `ensemble_SoftVoting_XGB_LGB_CB` probabilities, rewritten with exact `test.csv` IDs.
**CV reference**: ROC-AUC 0.95521 ± 0.00042 from `reports/ensemble_experiment_summary.csv`.
**Validation**: 270000 rows, `id,Heart Disease` columns, test ID order match, no NaN/inf, probabilities in [0, 1].
