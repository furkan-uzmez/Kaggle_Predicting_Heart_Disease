"""MLflow tracking helpers, system telemetry, and reproducibility for experiments."""

from __future__ import annotations

import json
import logging
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import mlflow
import mlflow.sklearn
import numpy as np
import psutil

logger = logging.getLogger(__name__)


def set_reproducibility(seed_value: int = 42) -> None:
    """Set seeds and PYTHONHASHSEED for repeatable sklearn / NumPy workflows."""
    os.environ["PYTHONHASHSEED"] = str(seed_value)
    random.seed(seed_value)
    np.random.seed(seed_value)


def _root_disk_path() -> str:
    if os.name == "nt":
        return os.environ.get("SystemDrive", "C:") + "\\"
    return "/"


class SystemMonitor:
    """Collect CPU, RAM, and disk stats for logging alongside experiments."""

    def __init__(self) -> None:
        self.start_time = time.time()
        self.start_memory = psutil.virtual_memory()
        _ = psutil.cpu_percent(interval=1)

    def get_system_stats(self) -> Dict[str, float]:
        cpu_percent = psutil.cpu_percent(interval=0.5)
        cpu_count = psutil.cpu_count() or 0
        freq = psutil.cpu_freq()
        cpu_freq = freq.current if freq else 0.0

        memory = psutil.virtual_memory()
        memory_used_mb = memory.used / (1024**2)
        memory_available_mb = memory.available / (1024**2)
        memory_percent = float(memory.percent)

        disk = psutil.disk_usage(_root_disk_path())
        disk_used_gb = disk.used / (1024**3)
        disk_free_gb = disk.free / (1024**3)
        disk_percent = float(disk.percent)

        process = psutil.Process()
        process_memory_mb = process.memory_info().rss / (1024**2)
        process_cpu_percent = process.cpu_percent(interval=0.1)

        return {
            "cpu_percent": float(cpu_percent),
            "cpu_count": float(cpu_count),
            "cpu_freq_mhz": float(cpu_freq),
            "memory_used_mb": float(memory_used_mb),
            "memory_available_mb": float(memory_available_mb),
            "memory_percent": memory_percent,
            "disk_used_gb": float(disk_used_gb),
            "disk_free_gb": float(disk_free_gb),
            "disk_percent": disk_percent,
            "process_memory_mb": float(process_memory_mb),
            "process_cpu_percent": float(process_cpu_percent),
        }

    def log_system_stats_to_mlflow(self, phase_name: str = "monitoring") -> Dict[str, float]:
        stats = self.get_system_stats()
        with mlflow.start_run(nested=True, run_name=f"{phase_name}_system_stats"):
            for metric_name, value in stats.items():
                if isinstance(value, (int, float)):
                    mlflow.log_metric(f"system_{metric_name}", value)
        return stats

    def get_training_duration_stats(self) -> Dict[str, Any]:
        elapsed_time = time.time() - self.start_time
        current_memory = psutil.virtual_memory()
        memory_delta_mb = (current_memory.used - self.start_memory.used) / (1024**2)
        peak_memory_mb = self.get_system_stats()["process_memory_mb"]
        return {
            "elapsed_time_seconds": elapsed_time,
            "memory_delta_mb": memory_delta_mb,
            "peak_memory_mb": peak_memory_mb,
            "avg_cpu_percent": psutil.cpu_percent(interval=1),
        }


class MLflowTracker:
    """Experiment lifecycle: URI, experiment record, CV metrics, artifacts."""

    def __init__(self, experiment_name: str, tracking_uri: str = "./mlruns") -> None:
        self.experiment_name = experiment_name
        self.tracking_uri = tracking_uri
        mlflow.set_tracking_uri(tracking_uri)

        existing = mlflow.get_experiment_by_name(experiment_name)
        if existing is None:
            experiment_id = mlflow.create_experiment(experiment_name)
        else:
            experiment_id = existing.experiment_id

        self.experiment_id = experiment_id
        mlflow.set_experiment(experiment_name)
        logger.info("MLflow experiment '%s' (%s)", experiment_name, experiment_id)

    def log_model_params(self, model_name: str, params: Dict[str, Any]) -> None:
        with mlflow.start_run(run_name=model_name):
            for key, value in params.items():
                mlflow.log_param(key, value)

    def log_cv_results(
        self,
        model_name: str,
        cv_results: Dict[str, Any],
        metrics: Optional[List[str]] = None,
    ) -> None:
        if metrics is None:
            metrics = ["roc_auc", "accuracy", "precision", "recall", "f1"]

        with mlflow.start_run(run_name=model_name):
            for metric in metrics:
                test_key = f"test_{metric}"
                train_key = f"train_{metric}"

                if test_key not in cv_results:
                    continue

                test_scores = cv_results[test_key]
                train_scores = cv_results.get(train_key)

                mlflow.log_metric(f"{metric}_test_mean", float(np.mean(test_scores)))
                mlflow.log_metric(f"{metric}_test_std", float(np.std(test_scores)))

                if train_scores is not None:
                    mlflow.log_metric(f"{metric}_train_mean", float(np.mean(train_scores)))
                    mlflow.log_metric(f"{metric}_train_std", float(np.std(train_scores)))

                for fold_idx, score in enumerate(test_scores):
                    mlflow.log_metric(f"{metric}_fold_{fold_idx}", float(score))

    def log_system_metrics(self, system_monitor: Optional[SystemMonitor] = None) -> None:
        monitor = system_monitor or SystemMonitor()
        stats = monitor.get_system_stats()
        for metric_name, value in stats.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(f"system_{metric_name}", value)

    def log_model(self, model: Any, artifact_path: str = "model") -> None:
        mlflow.sklearn.log_model(model, artifact_path)

    def log_artifact(self, local_path: str) -> None:
        mlflow.log_artifact(local_path)

    def log_feature_importance(
        self,
        importance_dict: Dict[str, float],
        artifact_name: str = "feature_importance.json",
    ) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(importance_dict, f)
            temp_path = f.name
        try:
            mlflow.log_artifact(temp_path, artifact_path="importances")
        finally:
            Path(temp_path).unlink(missing_ok=True)

    def end_run(self) -> None:
        mlflow.end_run()


class MLflowExperimentComparison:
    """Quick comparisons across runs (ROC-AUC and related CV metrics)."""

    @staticmethod
    def compare_runs(experiment_name: str, metric: str = "roc_auc_test_mean"):
        exp = mlflow.get_experiment_by_name(experiment_name)
        if exp is None:
            logger.warning("Experiment '%s' not found.", experiment_name)
            return None

        runs = mlflow.search_runs(experiment_ids=[exp.experiment_id], max_results=100)
        metric_col = f"metrics.{metric}"
        if metric_col not in runs.columns:
            logger.warning("Metric '%s' not found in runs.", metric)
            return None

        runs_sorted = runs.sort_values(metric_col, ascending=False)
        print(f"\n{'=' * 70}")
        print(f"Experiment: {experiment_name}")
        print(f"{'=' * 70}")
        display_cols = [c for c in ["run_name", "params", metric_col] if c in runs_sorted.columns]
        print(runs_sorted[display_cols].head(10).to_string())
        return runs_sorted

    @staticmethod
    def get_best_run(
        experiment_name: str, metric: str = "roc_auc_test_mean"
    ) -> tuple[Optional[str], Optional[float]]:
        runs = MLflowExperimentComparison.compare_runs(experiment_name, metric)
        if runs is None or len(runs) == 0:
            return None, None
        metric_col = f"metrics.{metric}"
        best_run = runs.iloc[0]
        return best_run["run_id"], float(best_run[metric_col])
