"""Data contract for incoming CSV batches."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from risk_assessment.config import FEATURES, ID_COLUMN, TARGET


@dataclass
class ValidationReport:
    file: str
    rows: int = 0
    labeled: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_fraction: dict[str, float] = field(default_factory=dict)
    duplicate_rows: int = 0

    @property
    def valid(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return {**asdict(self), "valid": self.valid}


def validate_frame(
    frame: pd.DataFrame, name: str, max_missing_fraction: float = 0.2
) -> tuple[pd.DataFrame, ValidationReport]:
    """Check one batch. Files with a target column are labeled, others unlabeled.

    Any error rejects the whole file: partially accepting a corrupt batch would
    silently bias training.
    """
    report = ValidationReport(file=name, rows=len(frame), labeled=TARGET in frame.columns)
    missing = [c for c in [ID_COLUMN, *FEATURES] if c not in frame.columns]
    if missing:
        report.errors.append(f"missing required columns: {missing}")
        return frame, report
    if frame.empty:
        report.errors.append("file has no rows")
        return frame, report

    columns = [ID_COLUMN, *FEATURES, *([TARGET] if report.labeled else [])]
    extra = sorted(set(frame.columns) - set(columns))
    if extra:
        report.warnings.append(f"ignored unexpected columns: {extra}")
    clean = frame[columns].copy()

    if clean[ID_COLUMN].isna().any():
        report.errors.append(f"{ID_COLUMN} contains missing values")
    for column in FEATURES:
        numeric = pd.to_numeric(clean[column], errors="coerce")
        if (numeric.isna() & clean[column].notna()).any():
            report.errors.append(f"{column} contains non-numeric values")
        if np.isinf(numeric).any():
            report.errors.append(f"{column} contains infinite values")
        if (numeric < 0).any():
            report.errors.append(f"{column} contains negative values")
        clean[column] = numeric.astype(float)
        fraction = float(numeric.isna().mean())
        report.missing_fraction[column] = fraction
        if fraction > max_missing_fraction:
            report.errors.append(f"{column} is {fraction:.0%} missing")
    if report.labeled:
        target = pd.to_numeric(clean[TARGET], errors="coerce")
        if not target.isin([0, 1]).all():
            report.errors.append(f"{TARGET} must contain only 0 or 1")
        else:
            clean[TARGET] = target.astype(int)
    report.duplicate_rows = int(clean.duplicated().sum())
    return clean, report
