"""Calls every API endpoint exposed by ``app.py`` and records the combined
responses to persistent storage for reporting purposes.
"""

import json
import logging
from pathlib import Path

import requests

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

with open(BASE_DIR / "config.json", "r") as f:
    config = json.load(f)

model_path = BASE_DIR / config["output_model_path"]
test_data_path = BASE_DIR / config["test_data_path"]

URL = "http://127.0.0.1:8000"


def call_api_endpoints(
    base_url: str = URL,
    output_path: Path = model_path,
    output_filename: str = "apireturns.txt",
) -> str:
    """Call the prediction, scoring, summarystats, and diagnostics endpoints.

    Args:
        base_url: Base URL where the Flask API is running.
        output_path: Directory to write the combined responses to.
        output_filename: Name of the combined output file.

    Returns:
        The combined, formatted text written to ``apireturns.txt``.
    """
    output_path.mkdir(parents=True, exist_ok=True)

    response1 = requests.post(
        f"{base_url}/prediction",
        json={"filepath": str(test_data_path / "testdata.csv")},
        timeout=30,
    )
    response2 = requests.get(f"{base_url}/scoring", timeout=30)
    response3 = requests.get(f"{base_url}/summarystats", timeout=30)
    response4 = requests.get(f"{base_url}/diagnostics", timeout=180)
    for resp in (response1, response2, response3, response4):
        resp.raise_for_status()
    response1, response2, response3, response4 = (
        r.json() for r in (response1, response2, response3, response4)
    )

    combined = {
        "prediction": response1,
        "scoring": response2,
        "summarystats": response3,
        "diagnostics": response4,
    }

    formatted = json.dumps(combined, indent=2)

    output_file = output_path / output_filename
    with open(output_file, "w") as f:
        f.write(formatted)
    logger.info("Wrote combined API responses to %s", output_file)

    return formatted


if __name__ == "__main__":
    import sys

    call_api_endpoints(output_filename=sys.argv[1] if len(sys.argv) > 1 else "apireturns.txt")
