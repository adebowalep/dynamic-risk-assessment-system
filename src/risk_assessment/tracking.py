"""Optional MLflow experiment tracking. The file registry stays authoritative."""

from __future__ import annotations

import logging
from typing import Any

from risk_assessment.config import Settings

logger = logging.getLogger(__name__)


def log_candidates(
    settings: Settings, dataset_version: str, runs: list[dict[str, Any]]
) -> bool:
    """Log one MLflow run per trained algorithm. Returns False when unavailable."""
    if not settings.tracking.mlflow:
        return False
    try:
        import mlflow
    except ImportError:
        logger.warning("tracking.mlflow is enabled but MLflow is not installed")
        return False
    settings.workspace.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(settings.workspace / 'mlflow.db').resolve()}")
    name = "risk-assessment"
    if mlflow.get_experiment_by_name(name) is None:
        artifacts = (settings.workspace / "mlartifacts").resolve().as_uri()
        mlflow.create_experiment(name, artifact_location=artifacts)
    mlflow.set_experiment(name)
    for run in runs:
        with mlflow.start_run(run_name=run["algorithm"]):
            mlflow.set_tags({"dataset_version": dataset_version, "selected": run["selected"]})
            mlflow.log_params({"algorithm": run["algorithm"], **run["params"]})
            mlflow.log_metrics({k: v for k, v in run["metrics"].items() if v is not None})
    return True
