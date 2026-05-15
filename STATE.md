# Proje durumu (implementation plan)

**Kaynak:** `implemantation_plan.md`
**Son güncelleme:** 2026-05-15

---

## Özet

| Metrik | Değer |
|--------|--------|
| **Şu anki görev** | Task 9 — Submission generation |
| **Tamamlanan görevler** | 9 / 11 (Task 0, Task 1, Task 2, Task 3, Task 4, Task 5, Task 6, Task 7, Task 8) |
| **Kalan görevler** | 2 (Task 9–10) |
| **Kabaca ilerleme** | ~82% |
| **Current Best** | RandomForestClassifier baseline — CV ROC-AUC 0.9523 ± 0.0004 |

---

## Faz ve görev haritası

| Faz | Görev | Konu | Durum |
|-----|--------|------|--------|
| Pre-phase | **Task 0** | MLflow & tracking utilities | Done |
| Phase 1 — EDA | **Task 1** | Veri yükleme ve ilk değerlendirme | Done |
| Phase 1 | **Task 2** | Derin feature analizi | Done |
| Phase 1 | **Task 3** | Target / sınıf dengesi | Done |
| Phase 2 | **Task 4** | Preprocessing pipeline | Done |
| Phase 2 | **Task 5** | Feature engineering | Done |
| Phase 3 | **Task 6** | Baseline modeller | Done |
| Phase 4 | **Task 7** | Ensemble (XGB/LGB/CB) | Done |
| Phase 5 | **Task 8** | Stacking & meta-learner | Done (smoke validation; full run recommended before submission) |
| Phase 6 | **Task 9** | Submission üretimi | Todo |
| Phase 6 | **Task 10** | İteratif iyileştirme | Todo |

---

## Repo ile doğrulanan teslimler

| Beklenen (plan) | Durum |
|-------------------|--------|
| `src/mlflow_utils.py`, `.mlflowignore` | Var (Task 0) |
| `notebooks/01_eda_exploration.ipynb` | Var (Task 1) |
| `notebooks/02_feature_engineering.ipynb` | Var (Task 4 preprocessing + Task 5 feature engineering; executed) |
| `notebooks/03_baseline_models.ipynb` | Var (Task 6 baseline models; executed) |
| `notebooks/04_ensemble_experiments.ipynb` | Var (Task 7 advanced ensemble; smoke-executed with `ENSEMBLE_FAST_MODE=1`) |
| `notebooks/05_stacking_meta_learner.ipynb` | Var (Task 8 stacking/meta-learner; smoke-executed with `STACKING_FAST_MODE=1`) |
| `notebooks/06_submission_generation.ipynb` | Yok → Task 9 |
| `src/preprocessing.py` | Var (Task 4) |
| `src/features.py` | Var (Task 5 feature engineering) |
| `src/models.py`, `src/validation.py` | Var (Task 6; Task 7 advanced registry XGBoost/LightGBM/CatBoost) |
| `src/stacking.py` | Var (Task 8 leakage-safe OOF stacking utilities) |
| `src/submission.py` | Yok → Task 9 |
| `tests/test_preprocessing.py`, `tests/test_features.py`, `tests/test_models_validation.py` | Var (Task 4–6 unit/integration tests) |
| `tests/test_stacking.py` | Var (Task 8 stacking unit/integration tests) |
| `data/processed/train_X_processed.csv`, `test_X_processed.csv`, `train_y.csv` | Var (Task 4; notebook execution output) |
| `data/processed/train_X_engineered.csv`, `test_X_engineered.csv` | Var (Task 5; 28 engineered features) |
| `reports/feature_distributions.png`, `categorical_target_rates.png`, `correlation_matrix.png`, `target_correlation_ranked.png` | Var (Task 2) |
| `reports/medical_feature_metadata.csv`, `categorical_target_rates.csv`, `target_correlations.csv`, `feature_target_statistics.csv`, `feature_chi_square_statistics.csv`, `medical_feature_decisions.csv` | Var (Task 2) |
| `reports/eda_summary.md` | Var (Task 3 target/class balance özeti) |
| `reports/target_class_balance.csv`, `target_balance_summary.csv`, `stratified_fold_balance.csv`, `target_distribution.png` | Var (Task 3) |
| `reports/engineered_feature_rationale.csv`, `engineered_feature_distributions.png`, `feature_importance.csv`, `feature_importance.png` | Var (Task 5) |
| `reports/baseline_results.csv`, `baseline_fold_metrics.csv`, `roc_*.png`, `confusion_matrix_*.csv` | Var (Task 6) |
| `reports/baseline_advanced_cv_summary.csv`, `ensemble_tuning_results.json`, `tuned_advanced_cv_summary.csv`, `ensemble_advanced_cv_summary.csv`, `ensemble_experiment_summary.csv`, `task7_ensemble_submission_probabilities.csv` | Var (Task 7 smoke execution artifacts) |
| `reports/stacking_base_oof_auc.csv`, `stacking_base_correlation.csv`, `stacking_meta_learner_summary.csv`, `stacking_comparison.png`, `task8_stacking_test_probabilities.csv` | Var (Task 8 smoke execution artifacts) |
| `reports/experiment_log.md` | Var (Task 4 preprocessing + Task 5 feature engineering + Task 6 baseline + Task 7 smoke + Task 8 smoke kaydı) |

---

## Task 8 notu

Smoke execution (`STACKING_FAST_MODE=1`, 2,000 stratified rows, 3-fold CV) sonucunda en iyi meta-learner `LogisticRegression` oldu (CV ROC-AUC 0.94545 ± 0.01335). En iyi base OOF model `CatBoost` idi (ROC-AUC 0.94600); stacking smoke sonucunda fark -0.00055 oldu. Bu nedenle submission seçimi öncesinde full-data Task 8 run önerilir; current best hâlâ Task 6 RandomForest baseline olarak bırakıldı.

---

## Sonraki adım

1. **Task 9:** `src/submission.py` ve `notebooks/06_submission_generation.ipynb` ile submission üretimi.

---

## Bu dosyayı güncelleme

Bir görev bittiğinde:

- Üstteki tablolarda **Durum** sütununu güncelle.
- **Tamamlanan görevler** sayısını ve **~%** değerini artır (`tamamlanan / 11`).
- **Şu anki görev** satırını bir sonraki Todo göreve kaydır.
- **Repo ile doğrulanan teslimler** bölümünü yeni dosyalar için güncelle.
