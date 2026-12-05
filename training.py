"""Model training module.

Trains a logistic regression model to predict client attrition risk using
the compiled dataset produced by ``ingestion.py``.
"""

import json
import logging
import pickle
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "config.json", "r") as f:
    config = json.load(f)

dataset_csv_path = BASE_DIR / config["output_folder_path"]
model_path = BASE_DIR / config["output_model_path"]

FEATURE_COLUMNS = ["lastmonth_activity", "lastyear_activity", "number_of_employees"]
TARGET_COLUMN = "exited"


def load_training_data(data_path: Path) -> pd.DataFrame:
    """Load the compiled training dataset.

    Args:
        data_path: Directory containing ``finaldata.csv``.

    Returns:
        The training dataset as a pandas DataFrame.
    """
    return pd.read_csv(data_path / "finaldata.csv")


def train_model(
    data_path: Path = dataset_csv_path, output_path: Path = model_path
) -> LogisticRegression:
    """Train a logistic regression attrition risk model and save it to disk.

    Reads ``finaldata.csv`` from ``data_path``, excludes the ``corporation``
    column, trains a logistic regression model on the remaining predictors
    against the ``exited`` target, and writes the fitted model to
    ``trainedmodel.pkl`` inside ``output_path``.

    Args:
        data_path: Directory containing the ingested ``finaldata.csv`` file.
        output_path: Directory where the trained model should be saved.

    Returns:
        The fitted LogisticRegression model.
    """
    output_path.mkdir(parents=True, exist_ok=True)

    df = load_training_data(data_path)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    logger.info("Training logistic regression on %d rows", len(df))

    model = LogisticRegression(
        C=1.0,
        class_weight=None,
        dual=False,
        fit_intercept=True,
        intercept_scaling=1,
        l1_ratio=None,
        max_iter=100,
        n_jobs=None,
        penalty="l2",
        random_state=0,
        solver="liblinear",
        tol=0.0001,
        verbose=0,
        warm_start=False,
    )
    model.fit(X, y)

    model_file_path = output_path / "trainedmodel.pkl"
    with open(model_file_path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Saved trained model to %s", model_file_path)

    return model


if __name__ == "__main__":
    train_model()
