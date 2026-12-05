"""Deterministic SYNTHETIC data for demonstrations and tests.

Nothing generated here describes real companies or real performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from risk_assessment.config import FEATURES, ID_COLUMN, TARGET

CONCEPTS = ("baseline", "shifted")


def generate(
    rows: int,
    seed: int,
    *,
    batch: str,
    activity_scale: float = 1.0,
    concept: str = "baseline",
    labeled: bool = True,
) -> pd.DataFrame:
    """Create one batch.

    Args:
        activity_scale: Multiplies activity features (covariate shift).
        concept: ``baseline`` or ``shifted``; the latter changes how features
            relate to attrition (concept drift).
        labeled: Whether to include the ``exited`` target.
    """
    if concept not in CONCEPTS:
        raise ValueError(f"concept must be one of {CONCEPTS}")
    rng = np.random.default_rng(seed)
    month = rng.lognormal(4.0, 1.0, rows)
    year = rng.lognormal(6.0, 1.0, rows)
    employees = rng.lognormal(3.5, 1.0, rows)
    z_month, z_year = np.log(month) - 4.0, np.log(year) - 6.0
    z_employees = np.log(employees) - 3.5
    if concept == "baseline":
        logit = -0.2 - 2.0 * z_month + 0.9 * z_year - 0.7 * z_employees
    else:
        logit = -0.2 + 0.6 * z_month - 2.0 * z_year + 1.3 * z_employees
    exited = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    frame = pd.DataFrame(
        {
            ID_COLUMN: [f"SYN-{batch}-{i:05d}" for i in range(rows)],
            FEATURES[0]: np.round(month * activity_scale),
            FEATURES[1]: np.round(year * activity_scale),
            FEATURES[2]: np.round(employees) + 1,
        }
    )
    if labeled:
        frame[TARGET] = exited
    return frame
