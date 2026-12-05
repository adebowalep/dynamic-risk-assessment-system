"""Data ingestion module.

Automatically discovers every CSV file inside the configured input folder,
combines them into a single de-duplicated dataset, and records which files
were ingested. This script is designed to work regardless of how many files
are present in the input folder or what they are named.
"""

import json
import logging
from pathlib import Path
from typing import List

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "config.json", "r") as f:
    config = json.load(f)

input_folder_path = BASE_DIR / config["input_folder_path"]
output_folder_path = BASE_DIR / config["output_folder_path"]


def find_csv_files(folder_path: Path) -> List[Path]:
    """Return a sorted list of every CSV file found in ``folder_path``.

    Args:
        folder_path: Directory to scan for CSV files.

    Returns:
        Sorted list of Path objects pointing at the discovered CSV files.
    """
    return sorted(folder_path.glob("*.csv"))


def merge_multiple_dataframe(
    input_path: Path = input_folder_path, output_path: Path = output_folder_path
) -> pd.DataFrame:
    """Ingest every CSV file in ``input_path`` into a single deduplicated dataset.

    Reads all CSV files found in ``input_path``, concatenates them into one
    pandas DataFrame, removes duplicate rows, and writes the result to
    ``finaldata.csv`` inside ``output_path``. Also writes ``ingestedfiles.txt``
    inside ``output_path`` recording the names of every file that was read.

    Args:
        input_path: Directory containing the raw CSV files to ingest.
        output_path: Directory where the compiled dataset and ingestion
            record should be written.

    Returns:
        The compiled, deduplicated pandas DataFrame.

    Raises:
        FileNotFoundError: If no CSV files are found in ``input_path``.
    """
    output_path.mkdir(parents=True, exist_ok=True)

    csv_files = find_csv_files(input_path)
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {input_path}")

    logger.info("Found %d CSV file(s) to ingest in %s", len(csv_files), input_path)

    dataframes = []
    ingested_filenames = []
    for csv_file in csv_files:
        logger.info("Reading %s", csv_file.name)
        df = pd.read_csv(csv_file)
        dataframes.append(df)
        ingested_filenames.append(csv_file.name)

    combined_df = pd.concat(dataframes, ignore_index=True)
    deduped_df = combined_df.drop_duplicates().reset_index(drop=True)

    logger.info(
        "Combined %d rows into %d unique rows after de-duplication",
        len(combined_df),
        len(deduped_df),
    )

    final_data_path = output_path / "finaldata.csv"
    deduped_df.to_csv(final_data_path, index=False)
    logger.info("Wrote compiled dataset to %s", final_data_path)

    ingested_files_path = output_path / "ingestedfiles.txt"
    with open(ingested_files_path, "w") as f:
        f.write("\n".join(ingested_filenames))
    logger.info("Wrote ingestion record to %s", ingested_files_path)

    return deduped_df


if __name__ == "__main__":
    merge_multiple_dataframe()
