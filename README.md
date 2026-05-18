# Kaggle Predicting Heart Disease

End-to-end machine learning project for Kaggle Playground Series S6E2, "Predicting Heart Disease". The goal is to predict the probability of `Heart Disease` for each test-set `id`; Kaggle evaluates submissions with ROC-AUC.

The project includes train-only EDA, leakage-safe preprocessing, deterministic feature engineering, baseline models, advanced gradient boosting ensembles, stacking experiments, MLflow tracking, validation utilities, and Kaggle-format submission generation.

## Project status

Current project state is tracked in `STATE.md`.

- Completed tasks: 10 / 11
- Current stage: Task 10 — iterative leaderboard/validation improvement
- Current best local CV result: `ensemble_SoftVoting_XGB_LGB_CB`
- CV ROC-AUC: `0.95521 ± 0.00042`
- Best full-data submission artifact: `data/submissions/submission_task7_full_data_ensemble_20260515_121408.csv`
- Kaggle upload notebook: `notebooks/07_kaggle_eda_features_ensemble.ipynb`

## Competition

- Competition: Playground Series S6E2 — Predicting Heart Disease
- Target: `Heart Disease`
- Submission columns: `id,Heart Disease`
- Metric: ROC-AUC between predicted probability and observed target
- Dataset caveat: the train/test data are synthetically generated from a model trained on a heart disease prediction dataset, so EDA findings should be treated as competition-specific signals rather than clinical conclusions.

## Repository layout

```text
.
├── src/
│   ├── preprocessing.py      # leakage-safe target split, encoding, scaling
│   ├── features.py           # deterministic medical/tabular feature engineering
│   ├── models.py             # reproducible baseline and advanced model registry
│   ├── validation.py         # StratifiedKFold CV, ROC-AUC, OOF validation helpers
│   ├── stacking.py           # leakage-safe OOF meta-feature and stacking utilities
│   ├── submission.py         # Kaggle submission generation/blending/validation
│   └── mlflow_utils.py       # MLflow tracking, reproducibility, system metrics
├── notebooks/
│   ├── 01_eda_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_ensemble_experiments.ipynb
│   ├── 05_stacking_meta_learner.ipynb
│   ├── 06_submission_generation.ipynb
│   └── 07_kaggle_eda_features_ensemble.ipynb
├── reports/                 # metrics, plots, experiment logs, validation summaries
├── tests/                   # unit/integration tests for reusable project modules
├── data/                    # processed data and submissions; ignored locally in .gitignore
├── STATE.md                 # implementation progress and current best result
├── requirements.txt
└── requirements-dev.txt
```

## Main workflow

1. EDA and data contract checks
   - Uses train-only statistics for missing values, duplicates, distributions, and target balance.
   - Keeps test-set inspection limited to schema and row-count alignment.

2. Preprocessing
   - Drops `id` from modeling features.
   - Encodes target as `Absence -> 0`, `Presence -> 1`.
   - Fits categorical encoders and numeric scalers on training data only.

3. Feature engineering
   - Adds deterministic medical/tabular features such as cholesterol/BP, max-HR/age, ST-depression/max-HR, BP/age, composite cardio risk, and pairwise interactions.
   - Expands processed features from 13 to 28.

4. Modeling and validation
   - Baselines: Logistic Regression, Decision Tree, Random Forest.
   - Advanced models: XGBoost, LightGBM, CatBoost.
   - Primary validation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` with ROC-AUC.
   - Current best: soft-voting XGBoost + LightGBM + CatBoost ensemble.

5. Submission generation
   - Generates Kaggle-format CSV files with exact `test.csv` ID order.
   - Validates row count, column order, ID order, finite probabilities, no missing values, and probability range `[0, 1]`.

## Results summary

Baseline model results from `reports/baseline_results.csv`:

| Model | CV ROC-AUC | Notes |
| --- | ---: | --- |
| RandomForestClassifier | 0.95226 ± 0.00042 | Best baseline |
| LogisticRegression | 0.95049 ± 0.00034 | Strong linear baseline |
| DecisionTreeClassifier | 0.94683 ± 0.00036 | Nonlinear baseline |

Advanced ensemble results from `reports/ensemble_experiment_summary.csv`:

| Model | CV ROC-AUC | Notes |
| --- | ---: | --- |
| SoftVoting XGB/LGB/CatBoost | 0.95521 ± 0.00042 | Current best |
| Tuned CatBoost | 0.95518 ± 0.00042 | Best single tuned model |
| Tuned LightGBM | 0.95502 ± 0.00042 | Fast and competitive |
| Tuned XGBoost | 0.95493 ± 0.00041 | Highest train AUC among tuned models |

Full-data Task 7 submission validation from `reports/task7_full_data_submission_validation.csv`:

- Rows: 270,000
- Columns: `id,Heart Disease`
- Test ID order: matches `test.csv`
- Probability range: `[0.000378, 0.999817]`
- Missing/invalid probabilities: none reported

## Setup

Use Python 3.12+ or the existing local virtual environment if available.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

The core dependencies are pandas, NumPy, scikit-learn, SciPy, matplotlib, seaborn, MLflow, XGBoost, LightGBM, and CatBoost.

## Data setup

Raw Kaggle files are expected under:

```text
playground-series-s6e2/train.csv
playground-series-s6e2/test.csv
playground-series-s6e2/sample_submission.csv
```

The repository ignores local raw and generated data directories, including `playground-series-s6e2/`, `data/`, and `kaggle_working/`. If you clone the project elsewhere, download the Kaggle competition data before executing notebooks.

## Run tests

```bash
source .venv/bin/activate
python -m pytest tests
```

Useful targeted checks:

```bash
python -m pytest tests/test_preprocessing.py tests/test_features.py
python -m pytest tests/test_models_validation.py
python -m pytest tests/test_stacking.py
python -m pytest tests/test_submission.py
```

## Execute notebooks

Run notebooks in order when rebuilding artifacts from scratch:

```bash
source .venv/bin/activate
jupyter nbconvert --to notebook --execute notebooks/01_eda_exploration.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/02_feature_engineering.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/03_baseline_models.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/04_ensemble_experiments.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/05_stacking_meta_learner.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/06_submission_generation.ipynb --inplace
```

For Kaggle, use the self-contained notebook:

```text
notebooks/07_kaggle_eda_features_ensemble.ipynb
```

It is designed to run as a single Kaggle Code notebook, using `/kaggle/input/playground-series-s6e2` as the input path and writing `/kaggle/working/submission.csv`.

## MLflow tracking

Local MLflow runs are written under `./mlruns` and are ignored by git.

To inspect experiments locally:

```bash
source .venv/bin/activate
mlflow ui --backend-store-uri ./mlruns
```

Then open the printed local URL in a browser.

## Reproducibility and leakage controls

Project guardrails:

- Use `random_state=42` where applicable.
- Use stratified cross-validation for binary target evaluation.
- Fit preprocessing and feature engineering decisions on training data only.
- Keep `id` out of model features and preserve it only for submission generation.
- Validate every submission before upload.
- Treat leaderboard feedback as a final external signal, not as a tuning target.

## Key artifacts

- `reports/eda_summary.md` — train-only EDA and target balance summary
- `reports/engineered_feature_rationale.csv` — rationale for engineered features
- `reports/baseline_results.csv` — baseline CV comparison
- `reports/ensemble_experiment_summary.csv` — advanced ensemble CV comparison
- `reports/stacking_meta_learner_summary.csv` — stacking smoke-run comparison
- `reports/submission_validation_summary.csv` — submission validation summary
- `reports/task7_full_data_submission_validation.csv` — full-data Task 7 submission validation
- `reports/experiment_log.md` — chronological experiment log
- `STATE.md` — current implementation state and next step

## Next steps

- Run full-data Task 8 stacking before using stacking/blend submissions as final leaderboard candidates.
- Use leaderboard feedback carefully for Task 10 iterative improvement.
- Prefer the full-data Task 7 soft-voting ensemble as the current strongest local submission baseline.
