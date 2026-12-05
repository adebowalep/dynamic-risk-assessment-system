"""End-to-end process automation for the dynamic risk assessment system.

Checks for new source data, re-ingests it if found, checks the deployed
model for performance drift against the newly ingested data, retrains and
redeploys if drift is detected, and then regenerates diagnostics/reports
(second-run files) whenever new data was processed.
This script is intended to be run on a schedule (see ``cronjob.txt``).
"""

import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Set

import requests

import apicalls
import deployment
import diagnostics  # noqa: F401  (imported for parity with project spec)
import ingestion
import reporting
import scoring
import training

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "config.json", "r") as f:
    config = json.load(f)

input_folder_path = BASE_DIR / config["input_folder_path"]
output_folder_path = BASE_DIR / config["output_folder_path"]
output_model_path = BASE_DIR / config["output_model_path"]
prod_deployment_path = BASE_DIR / config["prod_deployment_path"]
test_data_path = BASE_DIR / config["test_data_path"]


def get_ingested_filenames(prod_path: Path = prod_deployment_path) -> Set[str]:
    """Read the record of previously ingested file names from production.

    Args:
        prod_path: Directory containing the deployed ``ingestedfiles.txt``.

    Returns:
        Set of filenames previously ingested. Empty if no record exists yet.
    """
    ingested_files_record = prod_path / "ingestedfiles.txt"
    if not ingested_files_record.exists():
        return set()
    with open(ingested_files_record, "r") as f:
        return {line.strip() for line in f if line.strip()}


def get_source_filenames(input_path: Path = input_folder_path) -> List[str]:
    """List the names of every CSV file currently in the input folder.

    Args:
        input_path: Directory to scan for CSV files.

    Returns:
        List of CSV filenames found.
    """
    return [p.name for p in sorted(input_path.glob("*.csv"))]


def check_for_new_data() -> bool:
    """Determine whether the input folder contains any un-ingested files.

    Returns:
        True if at least one new CSV file is present, False otherwise.
    """
    previously_ingested = get_ingested_filenames()
    current_files = set(get_source_filenames())
    new_files = current_files - previously_ingested

    if new_files:
        logger.info("New data found: %s", sorted(new_files))
        return True

    logger.info("No new data found in %s", input_folder_path)
    return False


def check_for_model_drift() -> bool:
    """Check whether the deployed model has drifted relative to new data.

    Compares the F1 score recorded for the currently deployed model against
    a freshly computed F1 score using the deployed model and the newly
    ingested dataset. Drift is defined as the new score being lower than
    the previously recorded score.

    Returns:
        True if model drift is detected, False otherwise.
    """
    deployed_score_file = prod_deployment_path / "latestscore.txt"
    with open(deployed_score_file, "r") as f:
        deployed_score = float(f.read().strip())

    new_score = scoring.score_model(
        data_file=output_folder_path / "finaldata.csv",
        model_file=prod_deployment_path / "trainedmodel.pkl",
        output_path=None,
    )

    logger.info("Deployed score: %s | New data score: %s", deployed_score, new_score)

    drift_detected = new_score < deployed_score
    if drift_detected:
        logger.info("Model drift detected.")
    else:
        logger.info("No model drift detected.")
    return drift_detected


API_URL = "http://127.0.0.1:8000"


def _api_is_up() -> bool:
    try:
        requests.get(f"{API_URL}/summarystats", timeout=3)
        return True
    except requests.RequestException:
        return False


def run_diagnostics_and_reporting() -> None:
    """Regenerate the confusion matrix and API output for the deployed model.

    Writes ``confusionmatrix2.png`` and ``apireturns2.txt`` so the first-run
    ``confusionmatrix.png`` and ``apireturns.txt`` are preserved. If the Flask
    API is not already running (e.g. under cron) it is started for the
    duration of the API calls and stopped afterwards.
    """
    matrix_file = reporting.generate_confusion_matrix(output_filename="confusionmatrix2.png")

    # Optional extras (PDF report + time trends). They must never block the
    # required outputs, so failures are logged and ignored.
    try:
        reporting.generate_pdf_report(matrix_file)
    except Exception as exc:
        logger.warning("Could not build optional PDF report: %s", exc)

    server = None
    if not _api_is_up():
        logger.info("API not running; starting app.py temporarily.")
        server = subprocess.Popen(
            [sys.executable, "app.py"],
            cwd=BASE_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(30):
            if _api_is_up():
                break
            time.sleep(1)
    try:
        apicalls.call_api_endpoints(output_filename="apireturns2.txt")
    finally:
        if server is not None:
            server.terminate()
            server.wait(timeout=10)


def main() -> None:
    """Run the full automated monitoring and redeployment pipeline."""
    if not check_for_new_data():
        logger.info("Process ending: no new data to ingest.")
        return

    ingestion.merge_multiple_dataframe()

    if check_for_model_drift():
        logger.info("Retraining model on newly ingested data.")
        training.train_model()

        logger.info("Scoring newly trained model on test data.")
        scoring.score_model()

        logger.info("Deploying newly trained model to production.")
        deployment.store_model_into_pickle()
    else:
        logger.info("No drift: keeping the deployed model and baseline score.")
        # Record the newly ingested files as processed so the next scheduled
        # run does not treat them as new again. Model and score are untouched.
        shutil.copyfile(
            output_folder_path / "ingestedfiles.txt",
            prod_deployment_path / "ingestedfiles.txt",
        )

    logger.info("Regenerating diagnostics and reports for the deployed model.")
    run_diagnostics_and_reporting()

    logger.info("Full process complete.")


if __name__ == "__main__":
    main()
