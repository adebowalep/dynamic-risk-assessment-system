"""Model deployment module.

Copies the trained model, its latest score, and the record of ingested
files into the production deployment directory.
"""

import json
import logging
import shutil
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "config.json", "r") as f:
    config = json.load(f)

dataset_csv_path = BASE_DIR / config["output_folder_path"]
model_path = BASE_DIR / config["output_model_path"]
prod_deployment_path = BASE_DIR / config["prod_deployment_path"]


def store_model_into_pickle(
    model_path: Path = model_path,
    dataset_csv_path: Path = dataset_csv_path,
    prod_deployment_path: Path = prod_deployment_path,
) -> None:
    """Copy the latest trained model, score, and ingestion record to production.

    Copies ``trainedmodel.pkl`` and ``latestscore.txt`` from ``model_path``,
    and ``ingestedfiles.txt`` from ``dataset_csv_path``, into
    ``prod_deployment_path``.

    Args:
        model_path: Directory containing the trained model and score files.
        dataset_csv_path: Directory containing the ingestion record.
        prod_deployment_path: Directory to deploy the files into.

    Raises:
        FileNotFoundError: If any of the required source files are missing.
    """
    prod_deployment_path.mkdir(parents=True, exist_ok=True)

    files_to_copy = [
        model_path / "trainedmodel.pkl",
        model_path / "latestscore.txt",
        dataset_csv_path / "ingestedfiles.txt",
    ]

    for source_file in files_to_copy:
        if not source_file.exists():
            raise FileNotFoundError(f"Required deployment file not found: {source_file}")
        destination_file = prod_deployment_path / source_file.name
        shutil.copyfile(source_file, destination_file)
        logger.info("Copied %s -> %s", source_file, destination_file)


if __name__ == "__main__":
    store_model_into_pickle()
