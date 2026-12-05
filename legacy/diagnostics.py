"""Model and data diagnostics module.

Provides functions for generating predictions from the deployed model,
summarizing dataset statistics, checking for missing data, timing the
ingestion/training pipeline, and checking for outdated dependencies.
"""

import json
import logging
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Union

import pandas as pd
import pickle

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "config.json", "r") as f:
    config = json.load(f)

dataset_csv_path = BASE_DIR / config["output_folder_path"]
test_data_path = BASE_DIR / config["test_data_path"]
prod_deployment_path = BASE_DIR / config["prod_deployment_path"]

FEATURE_COLUMNS = ["lastmonth_activity", "lastyear_activity", "number_of_employees"]


def model_predictions(
    data: Optional[Union[pd.DataFrame, Path]] = None,
) -> List:
    """Generate predictions from the deployed production model.

    Args:
        data: A pandas DataFrame to score, or a path to a CSV file. If
            ``None``, the test dataset specified by ``test_data_path`` in
            config.json is used.

    Returns:
        A list of predictions, one per row of the input dataset.
    """
    if data is None:
        df = pd.read_csv(test_data_path / "testdata.csv")
    elif isinstance(data, pd.DataFrame):
        df = data
    else:
        df = pd.read_csv(data)

    model_file = prod_deployment_path / "trainedmodel.pkl"
    with open(model_file, "rb") as f:
        model = pickle.load(f)

    predictions = model.predict(df[FEATURE_COLUMNS])
    return predictions.tolist()


def dataframe_summary() -> List[Dict[str, float]]:
    """Calculate summary statistics for every numeric column of the ingested data.

    Reads ``finaldata.csv`` from the directory specified by
    ``output_folder_path`` in config.json and computes the mean, median,
    and standard deviation of each numeric column.

    Returns:
        A list of dictionaries, one per numeric column, each containing the
        column name and its mean, median, and standard deviation.
    """
    df = pd.read_csv(dataset_csv_path / "finaldata.csv")
    numeric_df = df.select_dtypes(include="number")

    summary = []
    for column in numeric_df.columns:
        column_data = numeric_df[column]
        summary.append(
            {
                "column": column,
                "mean": float(column_data.mean()),
                "median": float(column_data.median()),
                "std": float(column_data.std()),
            }
        )
    return summary


def missing_data() -> List[Dict[str, float]]:
    """Calculate the percentage of missing (NA) values in each column.

    Reads ``finaldata.csv`` from the directory specified by
    ``output_folder_path`` in config.json.

    Returns:
        A list of dictionaries, one per column, each containing the column
        name and the percentage of NA values it contains.
    """
    df = pd.read_csv(dataset_csv_path / "finaldata.csv")
    total_rows = len(df)

    percentages = []
    for column in df.columns:
        na_count = df[column].isna().sum()
        percent_na = (na_count / total_rows * 100) if total_rows else 0.0
        percentages.append({"column": column, "percent_na": float(percent_na)})
    return percentages


def execution_time() -> List[float]:
    """Measure how long the ingestion and training scripts take to run.

    Both steps run against a throwaway directory, so timing never overwrites
    the ingested dataset, the trained model, or anything in production.

    Returns:
        A two-element list: ``[ingestion_time, training_time]``, both in
        seconds.
    """
    import tempfile

    import ingestion
    import training

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        start_time = time.perf_counter()
        ingestion.merge_multiple_dataframe(ingestion.input_folder_path, tmp_path)
        ingestion_time = time.perf_counter() - start_time

        start_time = time.perf_counter()
        training.train_model(tmp_path, tmp_path)
        training_time = time.perf_counter() - start_time

    logger.info("ingestion took %.4f s, training took %.4f s", ingestion_time, training_time)
    return [ingestion_time, training_time]


def outdated_packages_list() -> List[List[str]]:
    """Compare installed and latest available versions of all dependencies.

    Reads package names from ``requirements.txt``. Installed versions come
    from package metadata; latest versions come from the PyPI JSON API. Nothing is installed, upgraded, or modified. If
    the index cannot be reached, the latest version is reported as
    ``"unavailable"`` rather than guessed.

    Returns:
        A list of ``[package_name, installed_version, latest_version]``
        rows.
    """
    from importlib import metadata

    with open(BASE_DIR / "requirements.txt", "r") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]
    package_names = [re.split(r"[=<>!~]", line)[0].strip() for line in lines]

    def latest_on_pypi(name: str) -> str:
        try:
            with urllib.request.urlopen(
                f"https://pypi.org/pypi/{name}/json", timeout=10
            ) as response:
                return json.load(response)["info"]["version"]
        except Exception as exc:  # network down, unknown package, ...
            logger.warning("Could not retrieve latest version of %s: %s", name, exc)
            return "unavailable"

    table = []
    for name in package_names:
        try:
            installed_version = metadata.version(name)
        except metadata.PackageNotFoundError:
            installed_version = "not installed"
        latest_version = latest_on_pypi(name)
        table.append([name, installed_version, latest_version])
    return table


if __name__ == "__main__":
    print(model_predictions())
    print(dataframe_summary())
    print(missing_data())
    print(execution_time())
    print(outdated_packages_list())
