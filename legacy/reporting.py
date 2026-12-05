"""Model reporting module.

Generates a confusion matrix plot comparing the deployed model's
predictions against actual outcomes on the test dataset.
"""

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn import metrics

import diagnostics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "config.json", "r") as f:
    config = json.load(f)

dataset_csv_path = BASE_DIR / config["output_folder_path"]
test_data_path = BASE_DIR / config["test_data_path"]
model_path = BASE_DIR / config["output_model_path"]

TARGET_COLUMN = "exited"


def generate_confusion_matrix(
    output_path: Path = model_path, output_filename: str = "confusionmatrix.png"
) -> Path:
    """Generate and save a confusion matrix plot for the deployed model.

    Loads the test dataset, gets predictions from the deployed production
    model via ``diagnostics.model_predictions``, computes a confusion
    matrix against the actual ``exited`` values, and saves a plot to disk.

    Args:
        output_path: Directory to save the confusion matrix plot in.
        output_filename: Filename to use for the saved plot.

    Returns:
        The path to the saved confusion matrix plot.
    """
    output_path.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(test_data_path / "testdata.csv")
    actual = test_df[TARGET_COLUMN]
    predicted = diagnostics.model_predictions(test_df)

    confusion_matrix = metrics.confusion_matrix(actual, predicted)
    logger.info("Confusion matrix:\n%s", confusion_matrix)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        confusion_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted: Stayed", "Predicted: Exited"],
        yticklabels=["Actual: Stayed", "Actual: Exited"],
    )
    plt.title("Confusion Matrix - Attrition Risk Model")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()

    plot_path = output_path / output_filename
    plt.savefig(plot_path)
    plt.close()
    logger.info("Saved confusion matrix plot to %s", plot_path)

    return plot_path


HISTORY_COLUMNS = [
    "timestamp",
    "f1_score",
    "ingestion_seconds",
    "training_seconds",
    "max_percent_na",
    "rows",
    "ingested_files",
]


def record_diagnostics_history(output_path: Path = model_path) -> pd.DataFrame:
    """Append one row of current diagnostics to ``diagnostics_history.csv``.

    Keeps the deployed F1 score, ingestion/training timings, worst missing-
    value percentage, row count, and number of ingested files from every run
    so time trends can be reported. Existing history is never overwritten.

    Returns:
        The full history as a DataFrame.
    """
    output_path.mkdir(parents=True, exist_ok=True)
    history_file = output_path / "diagnostics_history.csv"

    prod_path = BASE_DIR / config["prod_deployment_path"]
    f1_score = float((prod_path / "latestscore.txt").read_text().strip())
    ingestion_time, training_time = diagnostics.execution_time()
    missing = diagnostics.missing_data()
    ingested = [
        line for line in (prod_path / "ingestedfiles.txt").read_text().splitlines() if line.strip()
    ]

    row = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp.now().isoformat(timespec="seconds"),
                "f1_score": f1_score,
                "ingestion_seconds": ingestion_time,
                "training_seconds": training_time,
                "max_percent_na": max(m["percent_na"] for m in missing),
                "rows": len(pd.read_csv(dataset_csv_path / "finaldata.csv")),
                "ingested_files": len(ingested),
            }
        ],
        columns=HISTORY_COLUMNS,
    )
    row.to_csv(history_file, mode="a", header=not history_file.exists(), index=False)
    return pd.read_csv(history_file)


def generate_trend_plot(history: pd.DataFrame, output_path: Path = model_path) -> Path:
    """Plot F1, timings, and missing-value percentage across recorded runs."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    x = range(1, len(history) + 1)
    axes[0].plot(x, history["f1_score"], marker="o")
    axes[0].set_title("Deployed F1 score")
    axes[1].plot(x, history["ingestion_seconds"], marker="o", label="ingestion")
    axes[1].plot(x, history["training_seconds"], marker="o", label="training")
    axes[1].set_title("Timing (seconds)")
    axes[1].legend()
    axes[2].plot(x, history["max_percent_na"], marker="o")
    axes[2].set_title("Max % missing values")
    for ax in axes:
        ax.set_xlabel("Run #")
        ax.set_xticks(list(x))
    plt.tight_layout()
    plot_path = output_path / "trends.png"
    plt.savefig(plot_path)
    plt.close()
    return plot_path


def generate_pdf_report(
    confusion_matrix_file: Path,
    output_path: Path = model_path,
    output_filename: str = "report.pdf",
) -> Path:
    """Build a PDF with the confusion matrix, F1, statistics, and diagnostics.

    This is an additional deliverable; the required PNG/TXT outputs are
    produced separately and are not replaced.
    """
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    prod_path = BASE_DIR / config["prod_deployment_path"]
    styles = getSampleStyleSheet()

    def table(rows):
        t = Table(rows, hAlign="LEFT")
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                ]
            )
        )
        return t

    history = record_diagnostics_history(output_path)
    trend_file = generate_trend_plot(history, output_path)

    f1_score = (prod_path / "latestscore.txt").read_text().strip()
    ingested = (prod_path / "ingestedfiles.txt").read_text().split()
    summary = [["Column", "Mean", "Median", "Std"]] + [
        [r["column"], f"{r['mean']:.2f}", f"{r['median']:.2f}", f"{r['std']:.2f}"]
        for r in diagnostics.dataframe_summary()
    ]
    missing = [["Column", "% NA"]] + [
        [r["column"], f"{r['percent_na']:.2f}"] for r in diagnostics.missing_data()
    ]
    last = history.iloc[-1]

    story = [
        Paragraph("Dynamic Risk Assessment - Model Report", styles["Title"]),
        Paragraph(f"Generated {pd.Timestamp.now():%Y-%m-%d %H:%M}", styles["Normal"]),
        Spacer(1, 12),
        Paragraph(f"Deployed model F1 score: <b>{float(f1_score):.4f}</b>", styles["Normal"]),
        Paragraph(f"Ingested files: {', '.join(ingested)}", styles["Normal"]),
        Paragraph(
            f"Timing: ingestion {last['ingestion_seconds']:.3f}s, "
            f"training {last['training_seconds']:.3f}s",
            styles["Normal"],
        ),
        Spacer(1, 12),
        Paragraph("Confusion matrix (test data)", styles["Heading2"]),
        Image(str(confusion_matrix_file), width=300, height=250),
        Paragraph("Summary statistics", styles["Heading2"]),
        table(summary),
        Paragraph("Missing data", styles["Heading2"]),
        table(missing),
        Paragraph("Trends across runs", styles["Heading2"]),
        Image(str(trend_file), width=480, height=168),
    ]
    pdf_path = output_path / output_filename
    SimpleDocTemplate(str(pdf_path), pagesize=letter).build(story)
    logger.info("Saved PDF report to %s", pdf_path)
    return pdf_path


if __name__ == "__main__":
    generate_confusion_matrix()
