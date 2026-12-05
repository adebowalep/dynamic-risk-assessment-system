"""Classification metrics that report ``None`` when the data cannot support them."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn import metrics


def expected_calibration_error(y: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(scores, edges[1:-1]), 0, bins - 1)
    error = 0.0
    for b in range(bins):
        mask = index == b
        if mask.any():
            error += mask.mean() * abs(y[mask].mean() - scores[mask].mean())
    return float(error)


def evaluate(y: Any, scores: Any, threshold: float) -> dict[str, Any]:
    """Evaluate probability ``scores`` against binary labels ``y``."""
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    result: dict[str, Any] = {"n": int(len(y)), "positives": int(y.sum()), "threshold": threshold}
    if len(y) == 0:
        keys = ("precision", "recall", "f1", "roc_auc", "average_precision", "brier", "ece")
        return {**result, **dict.fromkeys(keys), "confusion_matrix": None}
    predicted = (scores >= threshold).astype(int)
    both = 0 < y.sum() < len(y)
    has_positive = y.sum() > 0
    result.update(
        precision=float(metrics.precision_score(y, predicted, zero_division=0)),
        recall=float(metrics.recall_score(y, predicted, zero_division=0)) if has_positive else None,
        f1=float(metrics.f1_score(y, predicted, zero_division=0)) if has_positive else None,
        roc_auc=float(metrics.roc_auc_score(y, scores)) if both else None,
        average_precision=float(metrics.average_precision_score(y, scores)) if both else None,
        brier=float(np.mean((scores - y) ** 2)),
        ece=expected_calibration_error(y, scores),
        confusion_matrix=metrics.confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    )
    return result


def single_row_latency_ms(model: Any, frame: pd.DataFrame, repeats: int = 30) -> float:
    """95th percentile of single-row ``predict_proba`` calls on this machine."""
    row = frame.iloc[:1]
    model.predict_proba(row)  # warm-up
    timings = []
    for _ in range(repeats):
        start = time.perf_counter()
        model.predict_proba(row)
        timings.append((time.perf_counter() - start) * 1000)
    return float(np.percentile(timings, 95))
