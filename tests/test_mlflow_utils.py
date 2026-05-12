"""Smoke tests for MLflow utilities."""

from pathlib import Path


def test_set_reproducibility_is_idempotent():
    from src.mlflow_utils import set_reproducibility

    set_reproducibility(42)
    set_reproducibility(42)


def test_system_monitor_returns_numeric_keys():
    from src.mlflow_utils import SystemMonitor

    stats = SystemMonitor().get_system_stats()
    assert "cpu_percent" in stats
    assert "memory_percent" in stats
    assert isinstance(stats["cpu_percent"], float)


def test_mlflow_tracker_creates_experiment(tmp_path: Path):
    from src.mlflow_utils import MLflowTracker

    uri = str(tmp_path / "mlruns")
    t = MLflowTracker("pytest-heart-disease", tracking_uri=uri)
    assert t.experiment_id is not None


def test_compare_runs_missing_experiment_returns_none():
    from src.mlflow_utils import MLflowExperimentComparison

    result = MLflowExperimentComparison.compare_runs("nonexistent-experiment-xyz")
    assert result is None
