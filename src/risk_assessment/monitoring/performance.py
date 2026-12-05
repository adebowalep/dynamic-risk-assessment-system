"""Performance monitoring. Only meaningful when ground-truth labels exist."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from risk_assessment.config import DriftConfig
from risk_assessment.models.evaluation import evaluate


def bootstrap_f1_interval(
    y: np.ndarray, predicted: np.ndarray, samples: int = 500, seed: int = 0
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(samples):
        i = rng.integers(0, len(y), len(y))
        values.append(f1_score(y[i], predicted[i], zero_division=0))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def performance_report(
    y: Any, scores: Any, threshold: float, baseline_f1: float | None, config: DriftConfig
) -> dict[str, Any]:
    """Flag deterioration only when the drop is both large and outside sampling noise."""
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    current = evaluate(y, scores, threshold)
    report: dict[str, Any] = {"metrics": current, "baseline_f1": baseline_f1, "f1_interval": None}
    if len(y) < config.min_samples or baseline_f1 is None or current["f1"] is None:
        return {**report, "status": "insufficient_data"}
    low, high = bootstrap_f1_interval(y, (scores >= threshold).astype(int))
    deteriorated = baseline_f1 - current["f1"] > config.performance_drop and high < baseline_f1
    return {
        **report,
        "f1_interval": [low, high],
        "status": "deteriorated" if deteriorated else "stable",
    }
