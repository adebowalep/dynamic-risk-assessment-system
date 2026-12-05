import pytest

from risk_assessment import pipeline
from risk_assessment.models.registry import ModelRegistry
from risk_assessment.storage import exclusive_lock


def test_lifecycle(settings, add_batch):
    registry = ModelRegistry(settings.workspace)
    add_batch("batch-001", rows=3000, seed=1)
    assert pipeline.run(settings)["outcome"] == "promoted"
    first = registry.production_version()

    assert pipeline.run(settings)["outcome"] == "no_change"
    assert len(registry.versions()) == 1

    add_batch("batch-002", rows=800, seed=3, activity_scale=2.5, labeled=False)
    waiting = pipeline.run(settings)
    assert waiting["outcome"] == "awaiting_labels"
    assert waiting["performance"] is None  # no labels, no F1
    assert registry.production_version() == first

    add_batch("batch-003", rows=3000, seed=5, activity_scale=2.5, concept="shifted")
    changed = pipeline.run(settings)
    assert changed["performance"]["status"] == "deteriorated"
    assert changed["outcome"] == "promoted"
    assert registry.production_version() != first
    assert registry.rollback("test") == first


def test_weak_candidate_is_rejected_and_champion_kept(settings, add_batch):
    add_batch("batch-001", rows=3000, seed=1)
    pipeline.run(settings)
    registry = ModelRegistry(settings.workspace)
    champion = registry.production_version()
    path = add_batch("batch-002", rows=3000, seed=9)
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(path)
    frame["exited"] = np.random.default_rng(0).integers(0, 2, len(frame))  # label noise
    frame.to_csv(path, index=False)
    report = pipeline.run(settings)
    assert report["outcome"] == "rejected"
    assert registry.production_version() == champion
    assert registry.metadata(report["candidate"]["version"])["status"] == "rejected"


def test_too_little_data_is_not_deployed(settings, add_batch):
    add_batch("batch-001", rows=60)
    assert pipeline.run(settings)["outcome"] == "rejected"
    assert ModelRegistry(settings.workspace).production_version() is None


def test_failed_run_is_retried(settings, add_batch, monkeypatch):
    add_batch("batch-001", rows=300)

    def boom(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "compare_algorithms", boom)
        with pytest.raises(OSError):
            pipeline.run(settings)
    assert pipeline.run(settings)["outcome"] != "no_change"


def test_concurrent_runs_are_refused(settings, add_batch):
    add_batch("batch-001", rows=10)
    with (
        exclusive_lock(settings.workspace / "state" / "pipeline.lock"),
        pytest.raises(RuntimeError),
    ):
        pipeline.run(settings)
