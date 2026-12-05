"""Monitoring pipeline: ingest, monitor, retrain when justified, gate deployment."""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from risk_assessment import tracking
from risk_assessment.config import FEATURES, TARGET, Settings
from risk_assessment.data.ingestion import IngestionResult, commit_manifest, ingest
from risk_assessment.models.evaluation import evaluate, single_row_latency_ms
from risk_assessment.models.promotion import decide
from risk_assessment.models.registry import ModelRegistry
from risk_assessment.models.training import compare_algorithms, select, split_frame
from risk_assessment.monitoring.drift import data_drift
from risk_assessment.monitoring.performance import performance_report
from risk_assessment.storage import (
    append_jsonl,
    exclusive_lock,
    now,
    read_json,
    read_jsonl,
    write_json,
)

logger = logging.getLogger(__name__)


def events_path(settings: Settings):
    return settings.workspace / "runs" / "events.jsonl"


def scores_for(model: Any, frame: pd.DataFrame):
    return model.predict_proba(frame[FEATURES])[:, 1]


def run(settings: Settings) -> dict[str, Any]:
    """Execute one monitoring cycle and return its report."""
    with exclusive_lock(settings.workspace / "state" / "pipeline.lock"):
        return _run(settings)


def _run(settings: Settings) -> dict[str, Any]:
    ingestion = ingest(settings)
    registry = ModelRegistry(settings.workspace)
    champion = registry.production_version()
    run_number = len(list((settings.workspace / "reports").glob("run-*.json"))) + 1
    report: dict[str, Any] = {
        "run_id": f"run-{run_number:04d}",
        "started": now(),
        "ingestion": ingestion.summary(),
        "champion_before": champion,
        "data_drift": None,
        "performance": None,
        "concept_drift_suspected": False,
        "retrain_reasons": [],
        "candidate": None,
    }
    if not ingestion.changed:
        append_jsonl(events_path(settings), {"event": "no_change"})
        logger.info("No new or modified data; nothing to do")
        return {**report, "outcome": "no_change"}

    reasons: list[str] = []
    new_labeled = ingestion.rows_from(ingestion.labeled)
    new_unlabeled = ingestion.rows_from(ingestion.unlabeled)
    parts = [f[FEATURES] for f in (new_labeled, new_unlabeled) if not f.empty]
    new_rows = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=FEATURES)
    if champion is None:
        reasons.append("no production model")
    elif not new_rows.empty:
        model = registry.load(champion)
        meta = registry.metadata(champion)
        current = new_rows[FEATURES].assign(score=scores_for(model, new_rows))
        drift = data_drift(registry.reference(champion), current, settings.drift)
        report["data_drift"] = drift
        if drift["status"] == "drift":
            reasons.append(f"data drift: {', '.join(drift['drifted_features']) or 'scores'}")
        if not new_labeled.empty:
            performance = performance_report(
                new_labeled[TARGET],
                scores_for(model, new_labeled),
                meta["threshold"],
                meta["validation"]["f1"],
                settings.drift,
            )
            report["performance"] = performance
            if performance["status"] == "deteriorated":
                reasons.append("performance deterioration on newly labeled data")
                report["concept_drift_suspected"] = drift["status"] != "drift"
    if ingestion.modified or ingestion.removed:
        reasons.append("source data modified or removed")
    report["retrain_reasons"] = reasons

    has_new_labels = not new_labeled.empty or bool(ingestion.modified or ingestion.removed)
    if not reasons:
        outcome = "monitored_no_retrain"
    elif not has_new_labels:
        outcome = "awaiting_labels"
    else:
        outcome = _retrain(settings, registry, ingestion, champion, report)

    report["outcome"] = outcome
    report["champion_after"] = registry.production_version()
    write_json(settings.workspace / "reports" / f"{report['run_id']}.json", report)
    append_jsonl(
        events_path(settings),
        {
            "event": outcome,
            "run_id": report["run_id"],
            "reasons": reasons,
            "dataset_version": ingestion.dataset_version,
            "production": report["champion_after"],
        },
    )
    commit_manifest(settings, ingestion)
    logger.info("%s: %s", report["run_id"], outcome)
    return report


def _retrain(
    settings: Settings,
    registry: ModelRegistry,
    ingestion: IngestionResult,
    champion: str | None,
    report: dict[str, Any],
) -> str:
    splits = split_frame(ingestion.labeled, settings)
    train, validation, test = splits["train"], splits["validation"], splits["test"]
    if train.empty or train[TARGET].nunique() < 2 or validation.empty:
        report["candidate"] = {"error": "not enough labeled data in both classes"}
        return "insufficient_data"

    models = compare_algorithms(train, settings)
    chosen = select(models, settings.training.selection_margin)
    comparison: list[dict[str, Any]] = []
    for m in models:
        metrics = evaluate(validation[TARGET], scores_for(m.pipeline, validation), m.threshold)
        comparison.append(
            {"algorithm": m.algorithm, "cv": m.cv, "validation": metrics, "selected": m is chosen}
        )
    tracking.log_candidates(
        settings,
        ingestion.dataset_version,
        [
            {
                "algorithm": m.algorithm,
                "params": m.params,
                "selected": m is chosen,
                "metrics": {
                    "cv_average_precision": m.cv["average_precision"],
                    "validation_f1": c["validation"]["f1"],
                    "validation_recall": c["validation"]["recall"],
                },
            }
            for m, c in zip(models, comparison, strict=True)
        ],
    )

    candidate = next(c["validation"] for c in comparison if c["selected"])
    candidate = {
        **candidate,
        "latency_ms": single_row_latency_ms(chosen.pipeline, validation[FEATURES]),
    }
    champion_metrics = None
    if champion:
        old = registry.load(champion)
        champion_metrics = evaluate(
            validation[TARGET],
            scores_for(old, validation),
            registry.metadata(champion)["threshold"],
        )
    decision = decide(candidate, champion_metrics, settings.promotion)
    # The test split is reported for transparency and never used by the gates.
    test_metrics = evaluate(test[TARGET], scores_for(chosen.pipeline, test), chosen.threshold)
    version = registry.register(
        chosen.pipeline,
        chosen.reference,
        {
            "algorithm": chosen.algorithm,
            "params": chosen.params,
            "threshold": chosen.threshold,
            "features": FEATURES,
            "dataset_version": ingestion.dataset_version,
            "rows": {k: len(v) for k, v in splits.items()},
            "positive_rate_train": float(train[TARGET].mean()),
            "cv": chosen.cv,
            "validation": candidate,
            "champion_on_same_validation": champion_metrics,
            "test": test_metrics,
            "comparison": comparison,
            "train_seconds": chosen.train_seconds,
            "run_id": report["run_id"],
        },
    )
    report["candidate"] = {
        "version": version,
        "algorithm": chosen.algorithm,
        "validation": candidate,
        "champion": champion_metrics,
        "test": test_metrics,
        "decision": decision,
    }
    if decision["promote"]:
        registry.promote(version, decision["reason"], decision)
        return "promoted"
    registry.reject(version, decision["reason"], decision)
    return "rejected"


def check_traffic(settings: Settings, limit: int = 5000) -> dict[str, Any]:
    """Drift check on features the API actually received. No labels, so no F1."""
    registry = ModelRegistry(settings.workspace)
    champion = registry.production_version()
    if champion is None:
        return {"status": "no_production_model"}
    records = [
        r for r in read_jsonl(settings.workspace / "predictions.jsonl") if r["version"] == champion
    ][-limit:]
    if not records:
        return {"status": "insufficient_data", "n": 0}
    current = pd.DataFrame([{**r["features"], "score": r["score"]} for r in records])
    return {
        "n": len(current),
        "version": champion,
        **data_drift(registry.reference(champion), current, settings.drift),
    }


def latest_report(settings: Settings) -> dict[str, Any] | None:
    paths = sorted((settings.workspace / "reports").glob("run-*.json"))
    return read_json(paths[-1]) if paths else None
