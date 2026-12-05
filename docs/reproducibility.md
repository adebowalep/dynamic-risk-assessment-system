# Reproducibility

Verified with Python 3.12 using `constraints.txt`.

```bash
python3.12 -m venv .venv
```

```bash
.venv/bin/pip install -c constraints.txt -e ".[serve,dashboard,tracking,dev]"
```

| Result | Command |
|---|---|
| Synthetic lifecycle demo (`docs/results/demo_summary.json`) | `.venv/bin/risk-platform demo` |
| Figures | `.venv/bin/python scripts/make_figures.py` |
| Course data cross-validation (`docs/results/course_cv.json`) | `.venv/bin/python scripts/course_experiment.py` |
| Course data pipeline run | `.venv/bin/risk-platform --config configs/course.toml run` |
| Tests | `.venv/bin/pytest` |
| MLflow UI after the demo | `.venv/bin/mlflow ui --backend-store-uri sqlite:///var/demo/mlflow.db` |

Data generation and training are seeded. Timestamps and latency vary, and results
may differ slightly across platforms or library versions.

Dashboard screenshots were captured from the running app in a headless browser
after the demo and 150 synthetic API requests plus 3 invalid ones. To recapture,
run `.venv/bin/streamlit run dashboard/app.py` and take screenshots.
