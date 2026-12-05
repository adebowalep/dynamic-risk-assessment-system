# Audit of the original implementation

The original coursework is preserved in [`legacy/`](../legacy). It runs from that
directory on a current scientific Python stack.

## Confirmed defects (reproduced or directly visible in the code)

| Area | Current implementation | Problem | Improvement | Priority |
|---|---|---|---|---|
| Dependencies | `requirements.txt` pins 2021 releases | Install fails on Python 3.12 (`numpy==1.20.1` needs `distutils`) | `pyproject.toml` plus verified `constraints.txt` | High |
| Data ingestion | New data = unseen filename | Editing a file in place goes unnoticed | SHA-256 manifest | High |
| Data ingestion | No validation | Missing columns or bad values reach training | Per-file data contract, quarantine | High |
| Monitoring | Drift = F1 on all ingested data lower than the stored test F1 | Scores include rows the model trained on; compares different datasets; called "drift" without looking at features | Score only newly arrived labeled rows; separate data drift | High |
| Deployment | Any retrain triggered by drift is deployed | A worse model can replace a better one | Promotion gates on identical validation rows | High |
| Deployment | Files overwritten in place | No history or rollback | Versioned registry with checksums | High |
| Evaluation | One 5-row test set | One row moves F1 by a large amount | Document the limit; report grouped CV | High |
| API | `/prediction` accepts a server file path | Caller chooses which file the server reads; errors reveal server paths | JSON instances with strict validation | High |
| API | `debug=True` when run directly; Flask secret in source (since removed) | Debugger exposure | App factory, gunicorn, no debug | High |
| API | `/diagnostics` retrains for timing and calls PyPI on each request | Slow, side effects, network dependency | Read-only endpoints | Medium |
| Testing | None | Regressions invisible | Unit and integration tests | High |
| CI/CD | None | No automated checks | GitHub Actions | Medium |
| Documentation | Coursework-level | Hard to evaluate or reproduce | This documentation set | Medium |

## Potential risks (not demonstrated)

| Risk | Note |
|---|---|
| Pickle loading | Safe only for trusted files. The new registry verifies checksums, which does not stop someone who can rewrite metadata. |
| Overlapping scheduled runs | The original had no lock. |
| Version skew | A committed legacy model had been pickled with a different scikit-learn than the one first used to load it. |

## Data findings

- Practice and source files hold 62 rows, 52 unique, covering only 26 corporation ids.
- 54% of unique rows are positive. Predicting "exited" for everyone scores F1 = 0.70.
- The test file has 5 rows.
