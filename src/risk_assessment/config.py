"""Settings loaded from a TOML profile, with environment variable overrides.

``RISK_CONFIG`` selects the profile file and ``RISK_WORKSPACE`` moves all
runtime state (registry, logs, reports) somewhere else.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

FEATURES = ["lastmonth_activity", "lastyear_activity", "number_of_employees"]
TARGET = "exited"
ID_COLUMN = "corporation"
DEFAULT_CONFIG = "configs/demo.toml"


@dataclass(frozen=True)
class SplitConfig:
    train: float = 0.6
    validation: float = 0.2
    salt: str = "risk-v1"


@dataclass(frozen=True)
class DataConfig:
    max_missing_fraction: float = 0.2


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    cv_folds: int = 5
    recent_labeled_files: int = 0  # 0 = use all labeled history
    selection_margin: float = 0.01
    candidates: tuple[str, ...] = ("logistic_regression", "random_forest", "hist_gradient_boosting")


@dataclass(frozen=True)
class PromotionConfig:
    primary_metric: str = "f1"
    min_improvement: float = 0.01
    min_recall: float = 0.5
    max_precision_drop: float = 0.05
    max_brier: float = 0.25
    max_latency_ms: float = 100.0
    min_validation_samples: int = 50
    min_validation_per_class: int = 10


@dataclass(frozen=True)
class DriftConfig:
    psi_threshold: float = 0.2
    ks_alpha: float = 0.01
    missing_delta: float = 0.05
    min_samples: int = 50
    min_drifted_features: int = 1
    performance_drop: float = 0.05


@dataclass(frozen=True)
class TrackingConfig:
    mlflow: bool = False


@dataclass(frozen=True)
class Settings:
    root: Path
    input_dirs: tuple[Path, ...]
    workspace: Path
    test_file: Path | None = None
    split: SplitConfig = field(default_factory=SplitConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    promotion: PromotionConfig = field(default_factory=PromotionConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)


def _section(cls: type, values: dict[str, Any]) -> Any:
    known = {f.name for f in fields(cls)}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in values.items()})


def load_settings(path: str | Path | None = None) -> Settings:
    """Load a profile. Relative paths resolve against the profile's parent's parent."""
    config_path = Path(path or os.environ.get("RISK_CONFIG", DEFAULT_CONFIG)).resolve()
    raw = tomllib.loads(config_path.read_text())
    root = config_path.parent.parent
    paths = raw["paths"]
    workspace = Path(os.environ.get("RISK_WORKSPACE") or root / paths["workspace"])
    test_file = paths.get("test_file")
    return Settings(
        root=root,
        input_dirs=tuple(root / p for p in paths["input_dirs"]),
        workspace=workspace,
        test_file=root / test_file if test_file else None,
        split=_section(SplitConfig, raw.get("split", {})),
        data=_section(DataConfig, raw.get("data", {})),
        training=_section(TrainingConfig, raw.get("training", {})),
        promotion=_section(PromotionConfig, raw.get("promotion", {})),
        drift=_section(DriftConfig, raw.get("drift", {})),
        tracking=_section(TrackingConfig, raw.get("tracking", {})),
    )
