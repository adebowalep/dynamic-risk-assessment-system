import pytest

from risk_assessment import pipeline
from risk_assessment.api import create_app
from risk_assessment.models.registry import ModelRegistry

ROW = {"lastmonth_activity": 10, "lastyear_activity": 120, "number_of_employees": 50}


@pytest.fixture
def client(settings, add_batch):
    add_batch("batch-001", rows=3000)
    pipeline.run(settings)
    return create_app(settings).test_client()


def test_read_endpoints(client):
    for path in ("/health", "/ready", "/model", "/scoring", "/summarystats", "/metrics"):
        assert client.get(path).status_code == 200, path


def test_prediction_and_traffic_monitoring(client, settings):
    response = client.post("/v1/predict", json={"instances": [ROW, ROW]})
    assert response.status_code == 200
    body = response.get_json()
    assert len(body["predictions"]) == 2
    assert 0 <= body["predictions"][0]["risk_score"] <= 1
    assert pipeline.check_traffic(settings)["status"] == "insufficient_data"
    assert client.get("/metrics").get_json()["prediction_requests"] == 1


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"instances": []},
        {"instances": [{**ROW, "lastmonth_activity": -1}]},
        {"instances": [{**ROW, "lastmonth_activity": "10"}]},
        {"instances": [{**ROW, "extra": 1}]},
        {"instances": [ROW] * 1001},
        {"filepath": "/etc/passwd"},
    ],
)
def test_invalid_requests(client, payload):
    assert client.post("/v1/predict", json=payload).status_code == 400


def test_transport_errors(client):
    assert client.post("/v1/predict", data="x").status_code == 415
    assert client.post("/v1/predict", data="{", content_type="application/json").status_code == 400
    big = "x" * 1_000_001
    assert client.post("/v1/predict", data=big, content_type="application/json").status_code == 413
    assert client.post("/prediction", json={}).status_code == 404


def test_missing_or_tampered_model_is_not_ready(settings, add_batch):
    assert create_app(settings).test_client().get("/ready").status_code == 503
    add_batch("batch-001", rows=3000)
    pipeline.run(settings)
    version = ModelRegistry(settings.workspace).production_version()
    (settings.workspace / "registry" / "models" / version / "model.joblib").write_bytes(b"x")
    response = create_app(settings).test_client().post("/v1/predict", json={"instances": [ROW]})
    assert response.status_code == 503
    assert "Checksum" not in response.get_data(as_text=True)
