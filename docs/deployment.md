# Deployment and operations

## Containers

```bash
docker compose up --build
```

This runs the synthetic demo once, then the API on `127.0.0.1:8000` and the
dashboard on `127.0.0.1:8501`. The image runs as a non-root user under gunicorn.
Compose re-runs the demo, resetting the demo workspace, on each `up`.

Neither service has authentication or TLS. Do not expose them beyond localhost
without an authenticating reverse proxy and rate limiting.

## Scheduling

```cron
*/10 * * * * cd /path/to/repo && .venv/bin/risk-platform --config configs/course.toml run >> var/schedule.log 2>&1
```

Anyone who previously scheduled the coursework `fullprocess.py` from the repository
root must update that entry: the script now lives in `legacy/`.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health`, `GET /ready` | Liveness; readiness requires a verified production model |
| `GET /model` | Version, threshold, metrics |
| `POST /v1/predict` | Up to 1000 instances, 1 MB body |
| `GET /scoring`, `GET /summarystats` | Read-only equivalents of the coursework endpoints |
| `GET /metrics` | Request count, errors, latency percentiles (JSON) |

The coursework `POST /prediction` (file path) and `GET /diagnostics` were removed
from the new API. Both remain in `legacy/app.py`.

## Data governance

The prediction log stores submitted feature values. Define retention before using
real data. Attrition scores can be biased or wrong; use them to prioritise human
follow-up, not to make automatic decisions about customers. This project has not
been audited or certified.
