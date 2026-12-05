"""Deterministic end-to-end demonstration on SYNTHETIC data.

Every batch is generated from fixed seeds. The decisions are whatever the real
pipeline and gates produce; nothing is scripted except the incoming data.
"""

from __future__ import annotations

import shutil
from typing import Any

from risk_assessment import pipeline
from risk_assessment.config import Settings
from risk_assessment.data.synthetic import generate
from risk_assessment.models.registry import ModelRegistry
from risk_assessment.storage import append_jsonl, write_json


def run_demo(settings: Settings) -> dict[str, Any]:
    """Reset the demo workspace and replay the scenario."""
    if "demo" not in settings.workspace.name:
        raise ValueError("The demo resets its workspace and only runs in a '*demo*' directory")
    shutil.rmtree(settings.workspace, ignore_errors=True)
    incoming = settings.input_dirs[0]
    incoming.mkdir(parents=True)
    steps: list[dict[str, Any]] = []

    def step(title: str, filename: str | None = None, frame=None) -> None:
        if filename and frame is not None:
            frame.to_csv(incoming / filename, index=False)
        report = pipeline.run(settings)
        candidate = report.get("candidate") or {}
        drift = report.get("data_drift") or {}
        performance = report.get("performance") or {}
        steps.append(
            {
                "step": title,
                "file": filename,
                "outcome": report["outcome"],
                "data_drift": drift.get("status"),
                "drifted_features": drift.get("drifted_features"),
                "performance": performance.get("status"),
                "new_data_f1": (performance.get("metrics") or {}).get("f1"),
                "concept_drift_suspected": report.get("concept_drift_suspected"),
                "reasons": report.get("retrain_reasons"),
                "rejected_files": report["ingestion"]["rejected"],
                "candidate_f1": (candidate.get("validation") or {}).get("f1"),
                "champion_f1": (candidate.get("champion") or {}).get("f1"),
                "decision": (candidate.get("decision") or {}).get("reason"),
                "production": report.get("champion_after", report["champion_before"]),
            }
        )

    step("Initial labeled history", "batch-001.csv", generate(3000, 1, batch="b1"))
    step("Re-run with unchanged inputs")
    step("Stable new batch", "batch-002.csv", generate(1500, 2, batch="b2"))
    step(
        "Shifted traffic, labels not yet available",
        "batch-003-unlabeled.csv",
        generate(800, 3, batch="b3", activity_scale=2.5, labeled=False),
    )
    step(
        "Labels arrive for shifted population",
        "batch-004.csv",
        generate(3000, 4, batch="b4", activity_scale=2.5),
    )
    step(
        "Relationship to attrition changes",
        "batch-005.csv",
        generate(3000, 5, batch="b5", activity_scale=2.5, concept="shifted"),
    )
    broken = generate(50, 6, batch="b6").drop(columns="lastyear_activity")
    step("Malformed file", "batch-006.csv", broken)

    registry = ModelRegistry(settings.workspace)
    before = registry.production_version()
    if before is None:
        raise RuntimeError("The demo did not deploy a model")
    restored = registry.rollback("demonstration rollback")
    append_jsonl(pipeline.events_path(settings), {"event": "rollback", "production": restored})
    registry.promote(before, "demonstration: restore after rollback")
    append_jsonl(pipeline.events_path(settings), {"event": "restored", "production": before})

    summary = {
        "label": "SYNTHETIC DEMONSTRATION DATA",
        "steps": steps,
        "rollback": {"from": before, "to": restored, "restored": before},
        "versions": [
            {k: v.get(k) for k in ("version", "algorithm", "status", "threshold")}
            for v in registry.versions()
        ],
    }
    write_json(settings.workspace / "demo_summary.json", summary)
    return summary
