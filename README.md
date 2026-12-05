# Dynamic Risk Assessment System

An ML pipeline that predicts client attrition risk, monitors the deployed model,
and retrains and redeploys it when performance drifts on new data.
Built for Udacity project CD0583.

## Pipeline

| Script | Purpose |
|---|---|
| `ingestion.py` | Combine and de-duplicate every CSV in the input folder |
| `training.py` | Train a logistic regression model |
| `scoring.py` | Compute the F1 score on the test data |
| `deployment.py` | Copy the model, score and ingestion record to production |
| `diagnostics.py` | Predictions, summary statistics, missing data, timing, dependency check |
| `reporting.py` | Confusion matrix, PDF report and run history |
| `app.py`, `wsgi.py` | Flask API |
| `apicalls.py` | Call all API endpoints and save the responses |
| `fullprocess.py` | Detect new data, check drift, retrain if needed, report |

Paths are set in `config.json`.

## Usage

Run from the repository root:

```bash
pip install -r requirements.txt
```

```bash
python app.py
```

```bash
python fullprocess.py
```

The versions pinned in `requirements.txt` come mostly from the course starter and
may be older than the ones needed to load the committed model.

## API

The server listens on port 8000.

| Endpoint | Method | Returns |
|---|---|---|
| `/prediction` | POST `{"filepath": "testdata/testdata.csv"}` | Predictions |
| `/scoring` | GET | F1 score of the deployed model |
| `/summarystats` | GET | Mean, median and standard deviation |
| `/diagnostics` | GET | Timing, missing data and package versions |

## Automation

`cronjob.txt` holds the cron entry that runs `fullprocess.py` every 10 minutes.
Adjust its paths for your machine.

## Outputs

- `practice_outputs/`: ingestion, model and score built from `practicedata/`
- `models/`: model, score, confusion matrices, API responses and reports
- `production_deployment/`: the deployed model and its records
