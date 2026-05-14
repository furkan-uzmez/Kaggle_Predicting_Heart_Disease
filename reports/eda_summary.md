# EDA Summary — Heart Disease Prediction

**Source notebook:** `notebooks/01_eda_exploration.ipynb`  
**Current completed EDA scope:** Task 1–3  
**Primary metric context:** ROC-AUC

## Task 3 — Target Analysis & Class Balance

### Target prevalence (train only)

| Class | Encoded target | Rows | Share |
|---|---:|---:|---:|
| Absence | 0 | 347,546 | 55.166% |
| Presence | 1 | 282,454 | 44.834% |

The majority/minority ratio is **1.230:1**, so the target is mildly imbalanced rather than severely skewed.

### Validation decision

Use `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` for upcoming model validation. The executed 5-fold check preserved the `Presence` rate in each train/validation split with a maximum absolute train-vs-validation prevalence delta of **0.0008 percentage points**.

### Modeling implications

- Keep ROC-AUC as the primary competition metric.
- Track sensitivity/specificity and calibration later for medical interpretation, but do not tune thresholds on test data.
- Use balanced class weights only as a model-training option inside CV; they do not replace stratified validation.

### Generated artifacts

- `reports/target_class_balance.csv`
- `reports/target_balance_summary.csv`
- `reports/target_distribution.png`
- `reports/stratified_fold_balance.csv`
