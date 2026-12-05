"""Flask API for the dynamic risk assessment system.

Exposes endpoints for model predictions, scoring, summary statistics, and
diagnostics so that the deployed model and its monitoring data can be
accessed programmatically.
"""

import json
import logging
import os
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request

import diagnostics
import scoring

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-only-not-a-secret")

with open(BASE_DIR / "config.json", "r") as f:
    config = json.load(f)

dataset_csv_path = BASE_DIR / config["output_folder_path"]
test_data_path = BASE_DIR / config["test_data_path"]
prod_deployment_path = BASE_DIR / config["prod_deployment_path"]


@app.route("/prediction", methods=["POST", "OPTIONS"])
def predict():
    """Return predictions from the deployed model for a given dataset.

    Expects a JSON body of the form ``{"filepath": "<path to a csv file>"}``.
    If no filepath is supplied, the configured test dataset is used.
    """
    try:
        payload = request.get_json(silent=True) or {}
        filepath = payload.get("filepath") or request.args.get("filepath")
        data_path = Path(filepath) if filepath else None
        if data_path is not None and not data_path.is_absolute():
            data_path = BASE_DIR / data_path

        predictions = diagnostics.model_predictions(data_path)
        return jsonify({"predictions": predictions}), 200
    except (FileNotFoundError, KeyError, ValueError, pd.errors.ParserError) as exc:
        logger.warning("Bad request to /prediction: %s", exc)
        return jsonify({"error": f"Invalid dataset: {exc}"}), 400
    except Exception as exc:  # pragma: no cover - defensive API error handling
        logger.exception("Error in /prediction endpoint")
        return jsonify({"error": str(exc)}), 500


@app.route("/scoring", methods=["GET", "OPTIONS"])
def stats():
    """Return the F1 score of the deployed model on the test dataset."""
    try:
        f1_score = scoring.score_model(
            data_file=test_data_path / "testdata.csv",
            model_file=prod_deployment_path / "trainedmodel.pkl",
            output_path=None,
        )
        return jsonify({"f1_score": f1_score}), 200
    except Exception as exc:  # pragma: no cover - defensive API error handling
        logger.exception("Error in /scoring endpoint")
        return jsonify({"error": str(exc)}), 500


@app.route("/summarystats", methods=["GET", "OPTIONS"])
def summarystats():
    """Return mean, median, and standard deviation for each numeric column."""
    try:
        summary = diagnostics.dataframe_summary()
        return jsonify({"summary_statistics": summary}), 200
    except Exception as exc:  # pragma: no cover - defensive API error handling
        logger.exception("Error in /summarystats endpoint")
        return jsonify({"error": str(exc)}), 500


@app.route("/diagnostics", methods=["GET", "OPTIONS"])
def diagnostics_endpoint():
    """Return missing-data percentages, execution timings, and dependency checks."""
    try:
        result = {
            "missing_data": diagnostics.missing_data(),
            "execution_time": diagnostics.execution_time(),
            "outdated_packages": diagnostics.outdated_packages_list(),
        }
        return jsonify(result), 200
    except Exception as exc:  # pragma: no cover - defensive API error handling
        logger.exception("Error in /diagnostics endpoint")
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True, threaded=True, use_reloader=False)
