# Proje durumu (implementation plan)

**Kaynak:** `implemantation_plan.md`
**Son güncelleme:** 2026-05-14

---

## Özet

| Metrik | Değer |
|--------|--------|
| **Şu anki görev** | Task 3 — Target Analysis & Class Balance |
| **Tamamlanan görevler** | 3 / 11 (Task 0, Task 1, Task 2) |
| **Kalan görevler** | 8 (Task 3–10) |
| **Kabaca ilerleme** | ~27% |

---

## Faz ve görev haritası

| Faz | Görev | Konu | Durum |
|-----|--------|------|--------|
| Pre-phase | **Task 0** | MLflow & tracking utilities | Done |
| Phase 1 — EDA | **Task 1** | Veri yükleme ve ilk değerlendirme | Done |
| Phase 1 | **Task 2** | Derin feature analizi | Done |
| Phase 1 | **Task 3** | Target / sınıf dengesi | Todo |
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
| `reports/experiment_log.md`, `eda_summary.md` | Yok |

---

## Sonraki adım

1. **Task 3:** `notebooks/01_eda_exploration.ipynb` içinde target dağılımı ve stratification stratejisi — `implemantation_plan.md` Task 3.

---

## Bu dosyayı güncelleme

Bir görev bittiğinde:

- Üstteki tablolarda **Durum** sütununu güncelle.
- **Tamamlanan görevler** sayısını ve **~%** değerini artır (`tamamlanan / 11`).
- **Şu anki görev** satırını bir sonraki Todo göreve kaydır.
- **Repo ile doğrulanan teslimler** bölümünü yeni dosyalar için güncelle.
