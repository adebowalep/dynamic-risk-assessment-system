"""Model scoring module.

Loads a trained model and a test dataset, computes the F1 score, and writes
the result to persistent storage.
"""

import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import pandas as pd
from sklearn import metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "config.json", "r") as f:
    config = json.load(f)

dataset_csv_path = BASE_DIR / config["output_folder_path"]
test_data_path = BASE_DIR / config["test_data_path"]
model_path = BASE_DIR / config["output_model_path"]

FEATURE_COLUMNS = ["lastmonth_activity", "lastyear_activity", "number_of_employees"]
TARGET_COLUMN = "exited"


def score_model(
    data_file: Path = test_data_path / "testdata.csv",
    model_file: Path = model_path / "trainedmodel.pkl",
    output_path: Optional[Path] = model_path,
) -> float:
    """Score a trained model against a dataset using the F1 score.

    Args:
        data_file: Path to the CSV dataset to score against.
        model_file: Path to the pickled trained model.
        output_path: Directory to write ``latestscore.txt`` to. If ``None``,
            the score is computed but not written to disk (useful for
            ad-hoc drift checks that should not overwrite the official
            recorded score).

    Returns:
        The F1 score as a float.
    """
    df = pd.read_csv(data_file)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    with open(model_file, "rb") as f:
        model = pickle.load(f)

    predictions = model.predict(X)
    f1_score = metrics.f1_score(y, predictions)
    logger.info("Computed F1 score: %s", f1_score)

    if output_path is not None:
        output_path.mkdir(parents=True, exist_ok=True)
        score_file_path = output_path / "latestscore.txt"
        with open(score_file_path, "w") as f:
            f.write(str(f1_score))
        logger.info("Wrote F1 score to %s", score_file_path)

    return f1_score


if __name__ == "__main__":
    score_model()
