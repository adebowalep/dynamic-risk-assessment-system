"""Read-only prediction API. No endpoint accepts file paths or changes models."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

import pandas as pd
from flask import Flask, g, jsonify, request
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException

from risk_assessment.api.schemas import Prediction, PredictionRequest, PredictionResponse
from risk_assessment.config import FEATURES, Settings, load_settings
from risk_assessment.models.registry import ModelRegistry, RegistryError
from risk_assessment.storage import append_jsonl, read_jsonl

logger = logging.getLogger(__name__)
MAX_BODY_BYTES = 1_000_000


class ChampionCache:
    """Holds the production model and reloads it after promotion or rollback."""

    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self._loaded: tuple[str, Any, dict] | None = None

    def get(self) -> tuple[str, Any, dict]:
        version = self.registry.production_version()
        if version is None:
            raise RegistryError("No production model has been deployed")
        if self._loaded is None or self._loaded[0] != version:
            model = self.registry.load(version)
            self._loaded = (version, model, self.registry.metadata(version))
        return self._loaded


def create_app(settings: Settings | None = None) -> Flask:
    settings = settings or load_settings()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BODY_BYTES
    registry = ModelRegistry(settings.workspace)
    champion = ChampionCache(registry)
    operations = settings.workspace / "operations.jsonl"

    def error(status: int, message: str, details: Any = None):
        body = {"error": {"status": status, "message": message}}
        if details is not None:
            body["error"]["details"] = details
        return jsonify(body), status

    @app.before_request
    def start_timer() -> None:
        g.start = time.perf_counter()

    @app.after_request
    def record(response):
        if request.path == "/v1/predict":
            append_jsonl(
                operations,
                {
                    "status": response.status_code,
                    "latency_ms": (time.perf_counter() - g.start) * 1000,
                },
            )
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.errorhandler(HTTPException)
    def http_error(exc: HTTPException):
        return error(exc.code or 500, exc.description or exc.name)

    @app.errorhandler(RegistryError)
    def not_ready(exc: RegistryError):
        logger.error("Model unavailable: %s", exc)
        return error(503, "Model is not available")

    @app.errorhandler(Exception)
    def unexpected(exc: Exception):
        logger.exception("Unhandled error")
        return error(500, "Internal server error")

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.get("/ready")
    def ready():
        version, _, _ = champion.get()
        return jsonify(status="ready", model_version=version)

    @app.get("/model")
    def model_info():
        _, _, meta = champion.get()
        keys = (
            "version",
            "algorithm",
            "created",
            "deployed",
            "dataset_version",
            "features",
            "threshold",
            "rows",
            "validation",
            "test",
        )
        return jsonify({k: meta.get(k) for k in keys})

    @app.post("/v1/predict")
    def predict():
        if not request.is_json:
            return error(415, "Content-Type must be application/json")
        try:
            payload = PredictionRequest.model_validate(request.get_json())
        except ValidationError as exc:
            details = [
                {"field": ".".join(map(str, e["loc"])), "message": e["msg"]}
                for e in exc.errors()[:20]
            ]
            return error(400, "Request validation failed", details)
        version, model, meta = champion.get()
        frame = pd.DataFrame([i.model_dump() for i in payload.instances])[FEATURES]
        scores = model.predict_proba(frame)[:, 1]
        request_id = uuid.uuid4().hex
        for features, score in zip(frame.to_dict("records"), scores, strict=True):
            append_jsonl(
                settings.workspace / "predictions.jsonl",
                {
                    "request_id": request_id,
                    "version": version,
                    "features": features,
                    "score": float(score),
                },
            )
        threshold = meta["threshold"]
        return jsonify(
            PredictionResponse(
                request_id=request_id,
                model_version=version,
                threshold=threshold,
                predictions=[
                    Prediction(risk_score=float(s), exited=int(s >= threshold)) for s in scores
                ],
            ).model_dump()
        )

    # Read-only equivalents of the original coursework endpoints.
    @app.get("/scoring")
    def scoring():
        version, _, meta = champion.get()
        return jsonify(
            model_version=version, f1_score=meta["test"]["f1"], split="test", n=meta["test"]["n"]
        )

    @app.get("/summarystats")
    def summary_statistics():
        version, _, _ = champion.get()
        features = registry.reference(version)[FEATURES]
        stats = [
            {
                "column": c,
                "mean": float(features[c].mean()),
                "median": float(features[c].median()),
                "std": float(features[c].std()),
                "percent_na": float(features[c].isna().mean() * 100),
            }
            for c in FEATURES
        ]
        return jsonify(model_version=version, source="training data", summary_statistics=stats)

    @app.get("/metrics")
    def metrics():
        records = read_jsonl(operations)
        latency = pd.Series([r["latency_ms"] for r in records], dtype=float)
        return jsonify(
            prediction_requests=len(records),
            errors=sum(r["status"] >= 400 for r in records),
            latency_ms_p50=float(latency.median()) if records else None,
            latency_ms_p95=float(latency.quantile(0.95)) if records else None,
        )

    return app
