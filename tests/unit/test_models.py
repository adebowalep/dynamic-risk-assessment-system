import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from risk_assessment.config import FEATURES, DriftConfig, PromotionConfig, load_settings
from risk_assessment.data.synthetic import generate
from risk_assessment.models.evaluation import evaluate
from risk_assessment.models.promotion import decide
from risk_assessment.models.registry import IntegrityError, ModelRegistry, RegistryError
from risk_assessment.models.training import compare_algorithms, select, split_frame
from risk_assessment.monitoring.drift import data_drift
from risk_assessment.monitoring.performance import performance_report


def test_splits_are_disjoint_by_corporation_and_stable(settings):
    frame = generate(500, 1, batch="a")
    first = split_frame(frame, settings)
    more = split_frame(pd.concat([frame, generate(500, 2, batch="b")]), settings)
    ids = {k: set(v.corporation) for k, v in first.items()}
    assert not ids["train"] & ids["validation"] and not ids["validation"] & ids["test"]
    for name, members in ids.items():
        assert members <= set(more[name].corporation)


def test_training_is_reproducible(all_candidates):
    train = split_frame(generate(600, 1, batch="a"), all_candidates)["train"]
    a = select(compare_algorithms(train, all_candidates), 0.01)
    b = select(compare_algorithms(train, all_candidates), 0.01)
    np.testing.assert_allclose(
        a.pipeline.predict_proba(train[FEATURES]), b.pipeline.predict_proba(train[FEATURES])
    )
    assert a.threshold == b.threshold


def test_pipeline_imputes_missing_features(settings):
    train = generate(300, 1, batch="a")
    model = compare_algorithms(train, settings)[0].pipeline
    row = pd.DataFrame([{f: np.nan for f in FEATURES}])
    assert 0 <= model.predict_proba(row)[0, 1] <= 1


def test_single_class_training_is_refused(settings):
    with pytest.raises(ValueError):
        compare_algorithms(generate(50, 1, batch="a").assign(exited=1), settings)


def test_metrics_are_none_when_undefined():
    result = evaluate([0, 0, 0], [0.1, 0.2, 0.3], 0.5)
    assert result["roc_auc"] is None and result["recall"] is None


def metrics(**overrides):
    base = {
        "n": 500,
        "positives": 200,
        "recall": 0.8,
        "precision": 0.8,
        "f1": 0.8,
        "brier": 0.15,
        "latency_ms": 5.0,
    }
    return {**base, **overrides}


def test_promotion_gates():
    config = PromotionConfig()
    assert decide(metrics(f1=0.85), metrics(), config)["promote"]
    for bad in (
        metrics(),
        metrics(f1=0.9, precision=0.6),
        metrics(f1=0.9, recall=0.2),
        metrics(f1=0.9, brier=0.4),
        metrics(f1=0.9, latency_ms=500.0),
        metrics(f1=0.9, n=10, positives=5),
    ):
        assert not decide(bad, metrics(), config)["promote"]


def register(registry):
    X = pd.DataFrame({f: [1.0, 2.0] for f in FEATURES})
    model = DummyClassifier().fit(X, [0, 1])
    return registry.register(model, X, {"algorithm": "dummy"})


def test_registry_promotion_rollback_and_integrity(tmp_path):
    registry = ModelRegistry(tmp_path)
    one, two = register(registry), register(registry)
    registry.promote(one, "first")
    with pytest.raises(RegistryError):
        registry.rollback("nothing earlier")
    registry.promote(two, "second", {"reason": "gates passed"})
    assert registry.rollback("bad release") == one
    assert registry.production_version() == one
    assert registry.metadata(two)["status"] == "rolled_back"
    registry.promote(two, "restore")
    assert registry.metadata(two)["decision"] == {"reason": "gates passed"}
    assert registry.rollback("again") == one
    actions = [h["action"] for h in registry.state()["history"]]
    assert actions == ["promote", "promote", "rollback", "promote", "rollback"]
    (tmp_path / "registry" / "models" / two / "model.joblib").write_bytes(b"tampered")
    with pytest.raises(IntegrityError):
        registry.promote(two, "should fail")
    assert registry.production_version() == one


def test_drift_responds_to_shift_only():
    config = DriftConfig(min_samples=100)
    reference = generate(2000, 1, batch="a")
    assert data_drift(reference, generate(2000, 2, batch="b"), config)["status"] == "stable"
    shifted = generate(2000, 3, batch="c", activity_scale=2.5)
    report = data_drift(reference, shifted, config)
    assert report["status"] == "drift"
    assert report["drifted_features"] == ["lastmonth_activity", "lastyear_activity"]
    assert data_drift(reference, shifted.head(20), config)["status"] == "insufficient_data"


def test_missingness_shift_is_drift():
    reference = generate(1000, 1, batch="a")
    current = generate(1000, 2, batch="b")
    current.loc[:150, "number_of_employees"] = np.nan
    report = data_drift(reference, current, DriftConfig())
    assert "number_of_employees" in report["drifted_features"]


def test_performance_deterioration_needs_enough_labels():
    y = np.tile([0, 1], 200)
    good = y * 0.8 + 0.1
    config = DriftConfig()
    assert performance_report(y, good, 0.5, 0.95, config)["status"] == "stable"
    assert performance_report(y, 1 - good, 0.5, 0.95, config)["status"] == "deteriorated"
    assert performance_report(y[:10], good[:10], 0.5, 0.95, config)["status"] == (
        "insufficient_data"
    )


def test_profiles_load_and_reject_unknown_keys(tmp_path):
    assert load_settings("configs/demo.toml").promotion.min_validation_samples == 100
    (tmp_path / "configs").mkdir()
    bad = tmp_path / "configs" / "bad.toml"
    bad.write_text('[paths]\ninput_dirs=["a"]\nworkspace="w"\n[drift]\ntypo=1\n')
    with pytest.raises(ValueError):
        load_settings(bad)
