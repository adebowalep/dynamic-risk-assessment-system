"""Rebuild README figures from a real run of the SYNTHETIC demo.

Usage: risk-platform demo && python scripts/make_figures.py
"""

import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from risk_assessment.config import FEATURES, load_settings  # noqa: E402
from risk_assessment.models.registry import ModelRegistry  # noqa: E402
from risk_assessment.storage import read_json  # noqa: E402

BLUE, ORANGE, GREY = "#2a6fbb", "#e07b24", "#8a8f98"


def save(fig, path) -> None:
    fig.patch.set_facecolor("white")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    settings = load_settings("configs/demo.toml")
    registry = ModelRegistry(settings.workspace)
    images = settings.root / "docs" / "images"
    images.mkdir(parents=True, exist_ok=True)
    summary = read_json(settings.workspace / "demo_summary.json")
    shutil.copy(
        settings.workspace / "demo_summary.json",
        settings.root / "docs" / "results" / "demo_summary.json",
    )
    first = registry.metadata("v0001")

    names = [c["algorithm"].replace("_", " ") for c in first["comparison"]]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(names))
    for offset, key, color in (
        (-0.25, "f1", BLUE),
        (0, "recall", ORANGE),
        (0.25, "average_precision", GREY),
    ):
        bars = ax.bar(
            x + offset,
            [c["validation"][key] for c in first["comparison"]],
            0.24,
            label=key.replace("_", " "),
            color=color,
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=8)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.15)
    ax.legend(ncols=3, loc="upper center", frameon=False)
    ax.set_title(f"SYNTHETIC data: validation metrics (n={first['validation']['n']})")
    save(fig, images / "model-comparison.png")

    reference = registry.reference("v0001")
    shifted = pd.read_csv(settings.input_dirs[0] / "batch-003-unlabeled.csv")
    report = read_json(settings.workspace / "reports" / "run-0003.json")["data_drift"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, feature in zip(axes, FEATURES, strict=True):
        bins = np.linspace(0, np.log1p(max(reference[feature].max(), shifted[feature].max())), 40)
        ax.hist(
            np.log1p(reference[feature]),
            bins,
            density=True,
            alpha=0.65,
            color=BLUE,
            label="training reference",
        )
        ax.hist(
            np.log1p(shifted[feature]),
            bins,
            density=True,
            alpha=0.65,
            color=ORANGE,
            label="shifted batch",
        )
        result = report["features"][feature]
        ax.set_title(f"{feature}\nPSI {result['psi']:.2f}: {result['status']}", fontsize=10)
        ax.set_xlabel("log(1 + value)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("SYNTHETIC covariate shift detected without labels", fontsize=11)
    save(fig, images / "drift-analysis.png")

    decided = [
        s
        for s in summary["steps"]
        if s["candidate_f1"] is not None and s["champion_f1"] is not None
    ]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(decided))
    for offset, key, label, color in (
        (-0.2, "champion_f1", "deployed model", GREY),
        (0.2, "candidate_f1", "candidate", BLUE),
    ):
        bars = ax.bar(x + offset, [s[key] for s in decided], 0.38, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=9)
    labels = [f"{s['step']}\n{s['outcome'].upper()}" for s in decided]
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 on the same validation rows")
    ax.legend(frameon=False)
    ax.set_title("SYNTHETIC demo: a higher F1 alone does not guarantee promotion", fontsize=11)
    save(fig, images / "promotion-decisions.png")


if __name__ == "__main__":
    main()
