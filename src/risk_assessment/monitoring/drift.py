"""Unlabeled distribution monitoring.

Continuous features use the Population Stability Index (effect size) together
with a two-sample Kolmogorov-Smirnov test (significance); both must agree.
Missingness is compared as a rate. Small samples are reported as insufficient
instead of being tested.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from risk_assessment.config import FEATURES, DriftConfig


def population_stability_index(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI using quantile bins of the reference distribution."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    size = len(edges) + 1
    expected = np.bincount(np.searchsorted(edges, reference, side="right"), minlength=size)
    actual = np.bincount(np.searchsorted(edges, current, side="right"), minlength=size)
    p = np.clip(expected / expected.sum(), 1e-4, None)
    q = np.clip(actual / actual.sum(), 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


def compare_column(reference: pd.Series, current: pd.Series, config: DriftConfig) -> dict[str, Any]:
    missing_reference = float(reference.isna().mean())
    missing_current = float(current.isna().mean()) if len(current) else 0.0
    ref, cur = reference.dropna().to_numpy(float), current.dropna().to_numpy(float)
    result: dict[str, Any] = {
        "n_reference": len(ref),
        "n_current": len(cur),
        "missing_reference": missing_reference,
        "missing_current": missing_current,
        "psi": None,
        "ks_statistic": None,
        "ks_pvalue": None,
        "status": "insufficient_data",
    }
    missing_shift = abs(missing_current - missing_reference) > config.missing_delta
    if min(len(ref), len(cur)) < config.min_samples:
        return result
    test = ks_2samp(ref, cur)
    psi = population_stability_index(ref, cur)
    drifted = (psi > config.psi_threshold and test.pvalue < config.ks_alpha) or missing_shift
    result.update(
        psi=psi,
        ks_statistic=float(test.statistic),
        ks_pvalue=float(test.pvalue),
        status="drift" if drifted else "stable",
    )
    return result


def data_drift(
    reference: pd.DataFrame, current: pd.DataFrame, config: DriftConfig
) -> dict[str, Any]:
    """Compare feature columns, and the ``score`` column when both frames have it."""
    features = {f: compare_column(reference[f], current[f], config) for f in FEATURES}
    drifted = [f for f, r in features.items() if r["status"] == "drift"]
    report: dict[str, Any] = {"features": features, "drifted_features": drifted, "prediction": None}
    if "score" in reference and "score" in current:
        report["prediction"] = compare_column(reference["score"], current["score"], config)
    if all(r["status"] == "insufficient_data" for r in features.values()):
        report["status"] = "insufficient_data"
    else:
        score_drift = bool(report["prediction"] and report["prediction"]["status"] == "drift")
        detected = len(drifted) >= config.min_drifted_features or score_drift
        report["status"] = "drift" if detected else "stable"
    return report
