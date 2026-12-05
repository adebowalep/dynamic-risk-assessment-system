# Dynamic Risk Assessment & Automated ML Monitoring Platform

*Client attrition scoring with drift monitoring, gated retraining, versioned models and rollback.*

[![CI](https://github.com/adebowalep/dynamic-risk-assessment-system/actions/workflows/ci.yml/badge.svg)](https://github.com/adebowalep/dynamic-risk-assessment-system/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=flat-square&logo=mlflow&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

![Monitoring dashboard overview](docs/images/monitoring-dashboard.png)
*The running dashboard after the synthetic demonstration. All figures in this README use synthetic data unless stated.*

## Overview

A model that was accurate at launch can quietly stop being so. This project scores
the risk that a corporate client leaves, watches incoming data and outcomes, and
replaces the deployed model only when a candidate passes explicit checks. It suits
teams studying or prototyping a small, auditable model lifecycle on one machine.

## Features

- CSV data contract, quarantine of bad files, SHA-256 change detection, idempotent runs
- Leakage-safe splits by company; logistic regression baseline vs random forest and gradient boosting
- Unlabeled data and prediction drift (PSI and KS) kept separate from labeled performance
- Configurable promotion gates, recorded rejections, versioned registry with checksums and rollback
- Validated Flask API, Streamlit dashboard, optional MLflow tracking
- Tests, linting, type checks, dependency audit and container checks in GitHub Actions

## Architecture

```mermaid
flowchart LR
    CSV[CSV batches] --> V[Validation and<br/>hash-based ingestion]
    V --> M[Drift and performance<br/>monitoring]
    M -->|reason and labels| T[Preprocessing and<br/>candidate training]
    T --> E[Evaluation on<br/>shared validation rows]
    T -.-> X[(MLflow<br/>experiments)]
    E --> P{Promotion gates}
    P -->|pass| R[(Model registry)]
    P -->|fail: recorded| R
    R --> A[Prediction API]
    A -->|logged features and scores| M
    R --> D[Dashboard]
    M --> D
```

## Model lifecycle

```mermaid
flowchart TD
    N{New or changed data?} -->|no| S[Stop]
    N -->|yes| C{Drift, deterioration,<br/>changed history or no model?}
    C -->|no| K[Keep champion]
    C -->|yes| L{New labels?}
    L -->|no| W[Await labels]
    L -->|yes| T[Train candidate] --> G{All gates pass?}
    G -->|yes| P[Promote; keep previous]
    G -->|no| J[Reject with reasons]
    P -.->|operator| B[Rollback]
```

## Quick start

Requires Python 3.12 on macOS or Linux.

```bash
git clone https://github.com/adebowalep/dynamic-risk-assessment-system.git
```

```bash
cd dynamic-risk-assessment-system
```

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -c constraints.txt -e ".[serve,dashboard,tracking,dev]"
```

Run the synthetic demonstration, then explore it:

```bash
.venv/bin/risk-platform demo
```

```bash
.venv/bin/risk-platform serve
```

```bash
.venv/bin/streamlit run dashboard/app.py
```

```bash
.venv/bin/pytest
```

Configuration: choose a profile with `--config` or `RISK_CONFIG`
([`.env.example`](.env.example); export the variables, `.env` is not read automatically).
Containers: `docker compose up --build` ([deployment notes](docs/deployment.md)).

### Prediction request

```bash
curl -X POST http://127.0.0.1:8000/v1/predict -H 'Content-Type: application/json' -d '{"instances":[{"lastmonth_activity":10,"lastyear_activity":120,"number_of_employees":50}]}'
```

The response holds `model_version`, `threshold`, a `request_id`, and for each
instance a `risk_score` and `exited` flag.

![Prediction form in the dashboard](docs/images/prediction-interface.png)
*Scoring a single hypothetical client.*

## Methodology

| | |
|---|---|
| Features | `lastmonth_activity`, `lastyear_activity`, `number_of_employees` |
| Target | `exited` (1 = client left) |
| Preprocessing | Median imputation, `log1p`, scaling |
| Selection | Grouped stratified CV on the training split; baseline preferred unless clearly beaten |
| Evaluation | Precision, recall, F1, ROC-AUC, PR-AUC, Brier, calibration error, confusion matrix |

Details: [training](docs/model-training.md), [monitoring and promotion](docs/model-monitoring.md),
[data pipeline](docs/data-pipeline.md), [architecture](docs/architecture.md).

## Results

### Original course data: too small to support conclusions

52 unique labeled rows, 26 companies. 4-fold grouped cross-validation, 20 shuffles,
default hyperparameters, threshold 0.5 ([raw](docs/results/course_cv.json)); mean ± standard deviation:

| Model | F1 | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Logistic regression | 0.600 ± 0.071 | 0.616 ± 0.094 | 0.594 ± 0.057 | 0.652 ± 0.047 |
| Random forest | 0.560 ± 0.045 | 0.570 ± 0.062 | 0.556 ± 0.038 | 0.633 ± 0.040 |
| Hist. gradient boosting | 0.560 ± 0.118 | 0.632 ± 0.175 | 0.479 ± 0.071 | 0.554 ± 0.047 |

With 54% positives, predicting "exited" for everyone scores F1 = 0.70, above all
three. The spread across shuffles also understates uncertainty. The pipeline
therefore refuses to deploy on this data under the default gates.

### Synthetic demonstration

Generated data, so these numbers show that the machinery behaves, not how well
attrition can be predicted. First model (v0001), logistic regression:

| Split | n | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Validation | 646 | 0.768 | 0.846 | 0.805 | 0.894 | 0.885 | 0.131 |
| Test (not used for any decision) | 595 | 0.756 | 0.827 | 0.790 | 0.862 | 0.850 | 0.150 |

![Validation metrics for three algorithms](docs/images/model-comparison.png)
*The baseline was kept: neither alternative beat it in cross-validation.*

![Feature distributions before and after a shift](docs/images/drift-analysis.png)
*Activity features shift; employee count does not. Detected without labels.*

![Candidate against champion F1 for two retrains](docs/images/promotion-decisions.png)
*The first candidate improved F1 but lost too much precision and was rejected. After the
relationship changed, the second was promoted.*

| Demo step | Outcome |
|---|---|
| Initial labeled history | Promoted v0001 |
| Unchanged inputs | No action |
| Stable batch | Monitored, no retraining |
| Shifted traffic without labels | Drift detected, awaiting labels |
| Labels for shifted population | v0002 rejected (precision 0.766 below 0.800 floor) |
| Relationship changes | v0003 promoted (F1 0.234 to 0.852 on the same rows) |
| Malformed file | Quarantined |
| Rollback | v0003 to v0001, then restored |

![Performance tab](docs/images/model-performance.png)
*Held-out metrics, confusion matrix, ROC and precision-recall curves for v0003.*

![Drift tab](docs/images/dashboard-drift.png)
*Per-feature drift statistics for a selected run.*

![Lifecycle tab](docs/images/model-lifecycle-history.png)
*Versions, decisions and deployment history, including the rollback.*

## Reproducibility

See [reproducibility](docs/reproducibility.md). The [audit](docs/audit.md) lists
what was wrong with the original implementation.

## Limitations and next steps

- No authentication, TLS, rate limiting or log rotation
- Single machine, POSIX file lock; no database or remote model store
- Delayed labels are supplied as CSVs, not joined to prediction logs automatically
- Reused validation rows can make gates optimistic over many retrains
- No fairness analysis, post-hoc calibration or alerting
- Not deployed to any cloud; not audited or certified

## Attribution

Started as Udacity coursework (project CD0583) and substantially extended. Udacity's
starter structure and datasets remain theirs; see [NOTICE](NOTICE.md). The original
implementation is in [`legacy/`](legacy). No open-source license is granted.

**Suleiman Ojo** · [suleimanojo.com](https://suleimanojo.com) · [github.com/adebowalep](https://github.com/adebowalep)
