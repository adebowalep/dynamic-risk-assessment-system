from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from risk_assessment.config import PromotionConfig, Settings, TrainingConfig
from risk_assessment.data.synthetic import generate


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    incoming = tmp_path / "demo" / "incoming"
    incoming.mkdir(parents=True)
    return Settings(
        root=tmp_path,
        input_dirs=(incoming,),
        workspace=tmp_path / "demo",
        training=TrainingConfig(candidates=("logistic_regression",), recent_labeled_files=1),
        promotion=PromotionConfig(
            min_recall=0.6,
            max_brier=0.22,
            max_latency_ms=1000,
            min_validation_samples=100,
            min_validation_per_class=20,
        ),
    )


@pytest.fixture
def add_batch(settings: Settings):
    def _add(name: str, rows: int = 1500, seed: int = 1, **kwargs) -> Path:
        path = settings.input_dirs[0] / f"{name}.csv"
        generate(rows, seed, batch=name, **kwargs).to_csv(path, index=False)
        return path

    return _add


@pytest.fixture
def all_candidates(settings: Settings) -> Settings:
    return replace(settings, training=TrainingConfig())
