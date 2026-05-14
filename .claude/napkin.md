# Napkin Runbook

## Curation Rules

- Re-prioritize on every read.
- Keep recurring, high-value notes only.
- Max 10 items per category.
- Each item includes date + "Do instead".

## Execution & Validation (Highest Priority)

1. **[2026-05-12] Graphify haritası**
   Do instead: Önce `graphify-out/obsidian/index.md` ile dosya seç; tüm repoyu tarama.

2. **[2026-05-12] MLflow tracking**
   Do instead: `src/mlflow_utils.py` içindeki `MLflowTracker` + `./mlruns`; ROC-AUC öncelikli metrikleri logla (`.agent/rules`).

## Shell & Command Reliability

1. **[2026-05-12] Graphify güncelleme**
   Do instead: Proje kökünde `.venv/bin/graphify update .` sonra `.venv/bin/graphify export obsidian --dir graphify-out/obsidian`.

2. **[2026-05-15] Notebook kernel cwd değişebilir**
   Do instead: Notebooklarda `PROJECT_ROOT = Path("/home/furkan/Projects/Kaggle_Predicting_Heart_Disease")` ile absolute root kullan; `src` importları ve veri yollarını buna göre kur.

## Domain Behavior Guardrails

1. **[2026-05-12] EDA istatistikleri train-only**
   Do instead: `.agent/rules/data-handling-rules.md` — null/dup/`describe`/hedef dağılımı yalnızca `train`; testte şema ve satır sayısı.

2. **[2026-05-12] Sentetik veri**
   Do instead: EDA ve leakage kontrollerinde sentetik uyarıyı göz önünde bulundur (`[[Synthetic tabular dataset caveat]]`).

## User Directives

1. **[2026-05-12] Kurallar sırası**
   Do instead: `.agent/rules` → graphify index → yalnızca ilgili dosyalar.
