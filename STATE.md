# Proje durumu (implementation plan)

**Kaynak:** `implemantation_plan.md`
**Son güncelleme:** 2026-05-14

---

## Özet

| Metrik | Değer |
|--------|--------|
| **Şu anki görev** | Task 4 — Create Preprocessing Pipeline |
| **Tamamlanan görevler** | 4 / 11 (Task 0, Task 1, Task 2, Task 3) |
| **Kalan görevler** | 7 (Task 4–10) |
| **Kabaca ilerleme** | ~36% |

---

## Faz ve görev haritası

| Faz | Görev | Konu | Durum |
|-----|--------|------|--------|
| Pre-phase | **Task 0** | MLflow & tracking utilities | Done |
| Phase 1 — EDA | **Task 1** | Veri yükleme ve ilk değerlendirme | Done |
| Phase 1 | **Task 2** | Derin feature analizi | Done |
| Phase 1 | **Task 3** | Target / sınıf dengesi | Done |
| Phase 2 | **Task 4** | Preprocessing pipeline | Todo |
| Phase 2 | **Task 5** | Feature engineering | Todo |
| Phase 3 | **Task 6** | Baseline modeller | Todo |
| Phase 4 | **Task 7** | Ensemble (XGB/LGB/CB) | Todo |
| Phase 5 | **Task 8** | Stacking & meta-learner | Todo |
| Phase 6 | **Task 9** | Submission üretimi | Todo |
| Phase 6 | **Task 10** | İteratif iyileştirme | Todo |

---

## Repo ile doğrulanan teslimler

| Beklenen (plan) | Durum |
|-------------------|--------|
| `src/mlflow_utils.py`, `.mlflowignore` | Var (Task 0) |
| `notebooks/01_eda_exploration.ipynb` | Var (Task 1) |
| `notebooks/02_feature_engineering.ipynb` … `06_…` | Yok → Task 2–6 |
| `src/preprocessing.py`, `features.py`, `models.py`, `validation.py`, `submission.py` | Yok → Task 4–9 |
| `reports/feature_distributions.png`, `categorical_target_rates.png`, `correlation_matrix.png`, `target_correlation_ranked.png` | Var (Task 2) |
| `reports/medical_feature_metadata.csv`, `categorical_target_rates.csv`, `target_correlations.csv`, `feature_target_statistics.csv`, `feature_chi_square_statistics.csv`, `medical_feature_decisions.csv` | Var (Task 2) |
| `reports/eda_summary.md` | Var (Task 3 target/class balance özeti) |
| `reports/target_class_balance.csv`, `target_balance_summary.csv`, `stratified_fold_balance.csv`, `target_distribution.png` | Var (Task 3) |
| `reports/experiment_log.md` | Yok |

---

## Sonraki adım

1. **Task 4:** `src/preprocessing.py` ve `notebooks/02_feature_engineering.ipynb` içinde train-only preprocessing pipeline — `implemantation_plan.md` Task 4.

---

## Bu dosyayı güncelleme

Bir görev bittiğinde:

- Üstteki tablolarda **Durum** sütununu güncelle.
- **Tamamlanan görevler** sayısını ve **~%** değerini artır (`tamamlanan / 11`).
- **Şu anki görev** satırını bir sonraki Todo göreve kaydır.
- **Repo ile doğrulanan teslimler** bölümünü yeni dosyalar için güncelle.
