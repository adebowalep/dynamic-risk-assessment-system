# Architecture

One installable package, `risk_assessment`, with a file-based workspace per profile.

| Module | Responsibility |
|---|---|
| `data/` | Data contract, content-hash ingestion, synthetic generator |
| `models/` | Training, evaluation, registry, promotion gates |
| `monitoring/` | Unlabeled drift, labeled performance |
| `pipeline.py` | One monitoring cycle under an exclusive lock |
| `api/` | Read-only Flask API |
| `dashboard/app.py` | Streamlit view of the workspace |
| `tracking.py` | Optional MLflow logging |

The processes communicate only through the workspace: the pipeline writes the
registry, reports and events; the API reads the registry and writes prediction
and operation logs; the dashboard reads all of them.

## Decisions and trade-offs

- **File registry as the source of truth, MLflow for experiments.** Promotion,
  rollback and integrity checks stay small, testable and usable without a
  tracking server. MLflow can be switched off.
- **Own PSI and KS monitoring instead of Evidently.** Three continuous features
  need little code and no extra dependency tree.
- **Logistic regression remains the default.** An alternative is selected only if
  it beats the baseline's cross-validated average precision by a margin.
- **Local files, not cloud services.** The whole system reproduces on one machine.
  The cost: no multi-host concurrency, and logs grow without rotation.
- **POSIX only** for the pipeline lock (`fcntl`).
