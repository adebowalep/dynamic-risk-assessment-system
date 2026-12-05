"""Repeated grouped cross-validation on the original fabricated course data.

Folds are grouped by corporation so one company never appears on both sides.
Usage: python scripts/course_experiment.py
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from risk_assessment.config import FEATURES, ID_COLUMN, TARGET, load_settings
from risk_assessment.data.ingestion import ingest
from risk_assessment.models.training import build_pipeline
from risk_assessment.storage import write_json

warnings.filterwarnings("ignore", category=UserWarning)
SEEDS, FOLDS = range(20), 4


def main() -> None:
    settings = load_settings("configs/course.toml")
    data = ingest(settings).labeled
    X, y, groups = data[FEATURES], data[TARGET].astype(int), data[ID_COLUMN]
    results = {}
    for name in settings.training.candidates:
        runs = []
        for seed in SEEDS:
            scores = np.zeros(len(data))
            folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=seed)
            for fit, held in folds.split(X, y, groups):
                pipeline, _ = build_pipeline(name, settings.training.seed)  # default settings
                pipeline.fit(X.iloc[fit], y.iloc[fit])
                scores[held] = pipeline.predict_proba(X.iloc[held])[:, 1]
            runs.append(
                {
                    "f1": f1_score(y, scores >= 0.5),
                    "recall": recall_score(y, scores >= 0.5),
                    "roc_auc": roc_auc_score(y, scores),
                    "average_precision": average_precision_score(y, scores),
                }
            )
        frame = pd.DataFrame(runs)
        results[name] = {
            m: {"mean": float(frame[m].mean()), "std": float(frame[m].std())} for m in frame
        }
    payload = {
        "data": "original fabricated course datasets",
        "rows": len(data),
        "corporations": int(groups.nunique()),
        "positive_rate": float(y.mean()),
        "protocol": f"{FOLDS}-fold stratified group CV, {len(SEEDS)} shuffles, "
        "default hyperparameters, threshold 0.5",
        "results": results,
    }
    write_json(settings.root / "docs" / "results" / "course_cv.json", payload)
    for name, values in results.items():
        print(name, {k: f"{v['mean']:.3f}±{v['std']:.3f}" for k, v in values.items()})
    print(len(data), int(groups.nunique()), float(y.mean()))


if __name__ == "__main__":
    main()
