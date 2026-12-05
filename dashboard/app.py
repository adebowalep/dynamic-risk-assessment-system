"""Streamlit monitoring dashboard. Reads only what the pipeline actually recorded."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn import metrics

from risk_assessment import pipeline
from risk_assessment.config import FEATURES, TARGET, load_settings
from risk_assessment.data.ingestion import ingest
from risk_assessment.models.registry import ModelRegistry
from risk_assessment.models.training import split_frame
from risk_assessment.storage import read_json, read_jsonl

st.set_page_config(page_title="Risk Monitoring", layout="wide")
settings = load_settings()
registry = ModelRegistry(settings.workspace)
version = registry.production_version()

st.title("Dynamic Risk Assessment Monitoring")
if "demo" in settings.workspace.name:
    st.warning("SYNTHETIC DEMONSTRATION DATA: these are not real customers or results.")
if version is None:
    st.info("No production model yet. Run `risk-platform demo` or `risk-platform run`.")
    st.stop()

meta = registry.metadata(version)
model = registry.load(version)
events = read_jsonl(pipeline.events_path(settings))
reports = [read_json(p) for p in sorted((settings.workspace / "reports").glob("run-*.json"))]
operations = read_jsonl(settings.workspace / "operations.jsonl")
predictions = read_jsonl(settings.workspace / "predictions.jsonl")


def show(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


overview, performance, drift, lifecycle, predict, operate = st.tabs(
    ["Overview", "Performance", "Data & Drift", "Lifecycle", "Predict", "Operations"]
)

with overview:
    a, b, c, d = st.columns(4)
    a.metric("Production model", version)
    b.metric("Validation F1", show(meta["validation"]["f1"]))
    c.metric("Test F1", show(meta["test"]["f1"]))
    d.metric("Logged predictions", len(predictions))
    retrains = [e for e in events if e["event"] in ("promoted", "rejected")]
    st.table(
        pd.DataFrame(
            {
                "value": [
                    meta["algorithm"],
                    meta["deployed"],
                    meta["dataset_version"],
                    reports[-1]["started"] if reports else "n/a",
                    retrains[-1]["ts"] if retrains else "n/a",
                    reports[-1]["outcome"] if reports else "n/a",
                ]
            },
            index=[
                "Algorithm",
                "Deployed",
                "Dataset version",
                "Last monitoring run",
                "Last retraining",
                "Last outcome",
            ],
        )
    )

with performance:
    st.subheader("Held-out metrics at the time of training")
    keys = ["n", "precision", "recall", "f1", "roc_auc", "average_precision", "brier", "ece"]
    st.dataframe(
        pd.DataFrame({split: {k: meta[split][k] for k in keys} for split in ("validation", "test")})
    )
    test = split_frame(ingest(settings).labeled, settings)["test"]
    if len(test) and test[TARGET].nunique() == 2:
        scores = pipeline.scores_for(model, test)
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        matrix = metrics.confusion_matrix(test[TARGET], scores >= meta["threshold"])
        metrics.ConfusionMatrixDisplay(matrix, display_labels=["stayed", "exited"]).plot(
            ax=axes[0], colorbar=False, cmap="Blues"
        )
        metrics.RocCurveDisplay.from_predictions(test[TARGET], scores, ax=axes[1])
        metrics.PrecisionRecallDisplay.from_predictions(test[TARGET], scores, ax=axes[2])
        axes[0].set_title("Confusion matrix (current test split)")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("The current test split cannot support curves.")
    st.subheader("Algorithm comparison (validation split)")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "algorithm": c["algorithm"],
                    "selected": c["selected"],
                    "cv average precision": c["cv"]["average_precision"],
                    "validation f1": c["validation"]["f1"],
                    "validation recall": c["validation"]["recall"],
                }
                for c in meta["comparison"]
            ]
        ),
        hide_index=True,
    )
    trend = [
        {"run": r["run_id"], "F1 on newly labeled data": r["performance"]["metrics"]["f1"]}
        for r in reports
        if r.get("performance")
    ]
    if trend:
        st.subheader("Champion F1 on newly labeled batches")
        st.line_chart(pd.DataFrame(trend).set_index("run"))

with drift:
    checked = [r for r in reports if r.get("data_drift")]
    st.subheader("Validation of the latest run")
    if reports:
        st.json(reports[-1]["ingestion"], expanded=False)
    if not checked:
        st.info("No drift check has run yet.")
    else:
        run_id = st.selectbox("Run", [r["run_id"] for r in checked], index=len(checked) - 1)
        report = next(r for r in checked if r["run_id"] == run_id)["data_drift"]
        st.metric("Drift status", report["status"])
        table = {**report["features"]}
        if report.get("prediction"):
            table["prediction score"] = report["prediction"]
        columns = pd.DataFrame(table).T
        columns["ks_pvalue"] = columns["ks_pvalue"].map(
            lambda p: "n/a" if pd.isna(p) else f"{p:.2g}"
        )
        st.dataframe(columns)
    st.subheader("Training reference vs all current input rows (log scale)")
    data = ingest(settings)
    parts = [f[FEATURES] for f in (data.labeled, data.unlabeled) if not f.empty]
    current = pd.concat(parts, ignore_index=True)
    reference = registry.reference(version)
    fig, axes = plt.subplots(1, len(FEATURES), figsize=(13, 3.5))
    for ax, feature in zip(axes, FEATURES, strict=True):
        bins = np.linspace(0, np.log1p(max(current[feature].max(), reference[feature].max())), 40)
        ax.hist(
            np.log1p(reference[feature].dropna()), bins, density=True, alpha=0.6, label="reference"
        )
        ax.hist(
            np.log1p(current[feature].dropna()), bins, density=True, alpha=0.6, label="all inputs"
        )
        ax.set_title(feature)
    axes[0].legend()
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Missing values (%) in current inputs")
    st.dataframe((current.isna().mean() * 100).rename("percent missing"))

with lifecycle:
    st.subheader("Model versions")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "version": v["version"],
                    "status": v["status"],
                    "algorithm": v["algorithm"],
                    "validation f1": v["validation"]["f1"],
                    "dataset": v["dataset_version"],
                    "decision": (v.get("decision") or {}).get("reason"),
                }
                for v in registry.versions()
            ]
        ),
        hide_index=True,
    )
    st.subheader("Deployment history")
    st.dataframe(pd.DataFrame(registry.state()["history"]), hide_index=True)
    chosen = st.selectbox("Promotion checks for", [v["version"] for v in registry.versions()])
    decision = registry.metadata(chosen).get("decision")
    if decision:
        st.dataframe(pd.DataFrame(decision["checks"]), hide_index=True)

with predict:
    with st.form("predict"):
        values = {
            "lastmonth_activity": st.number_input("Activity, last month", 0.0, value=60.0),
            "lastyear_activity": st.number_input("Activity, last year", 0.0, value=400.0),
            "number_of_employees": st.number_input("Employees", 0.0, value=30.0),
        }
        submitted = st.form_submit_button("Score")
    if submitted:
        score = float(pipeline.scores_for(model, pd.DataFrame([values]))[0])
        st.metric("Risk score", f"{score:.3f}")
        label = "at risk" if score >= meta["threshold"] else "not flagged"
        st.write(f"Threshold {meta['threshold']:.2f}: **{label}** (model {version})")
    st.caption("A score is a prompt for human follow-up, not a decision about a customer.")

with operate:
    if operations:
        frame = pd.DataFrame(operations)
        a, b, c = st.columns(3)
        a.metric("API prediction requests", len(frame))
        b.metric("Error rate", f"{(frame.status >= 400).mean():.1%}")
        c.metric("p95 latency (ms)", f"{frame.latency_ms.quantile(0.95):.1f}")
    else:
        st.info("No API requests recorded in this workspace.")
    st.subheader("Pipeline events")
    st.dataframe(pd.DataFrame(events).iloc[::-1], hide_index=True)
