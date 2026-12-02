"""API contract tests (FastAPI TestClient).  Author: Shanmuga Velan V (BITS ID: 2025EM1200120)"""
import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tests.conftest import make_tx, requires_artifacts

pytestmark = requires_artifacts


@pytest.fixture(scope="module")
def client():
    from serving.app import app
    with TestClient(app) as c:          # context manager runs the lifespan (model load)
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["primary_loaded"] and body["model_version"]


def test_predict_ok(client):
    r = client.post("/predict", json=make_tx())
    assert r.status_code == 200
    b = r.json()
    assert b["transaction_id"] == "t-1"
    assert 0 <= b["fraud_probability"] <= 1
    assert b["decision"] in ("APPROVE", "REVIEW")
    assert b["model_used"] == "primary_lightgbm"
    assert "X-Request-ID" in r.headers and "X-Process-Time-ms" in r.headers


@pytest.mark.parametrize("payload", [
    make_tx(Amount=-3),
    make_tx(V2=1e6),
    make_tx(extra_field=1),
    {"Time": 1.0},
    {},
])
def test_predict_malformed_returns_422(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 422
    assert r.json()["error"] == "invalid_payload"


def test_predict_rejects_nan_literal(client):
    body = '{"Time": 1, "Amount": NaN}'
    r = client.post("/predict", content=body, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_predict_non_json_body(client):
    r = client.post("/predict", content="not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_missing_features_get_warning(client):
    r = client.post("/predict", json=make_tx(V3=None, V4=None))
    assert r.status_code == 200
    assert any("imputed" in w for w in r.json()["warnings"])


def test_batch(client):
    txs = [make_tx(transaction_id=f"b{i}") for i in range(5)]
    r = client.post("/predict/batch", json={"transactions": txs})
    assert r.status_code == 200
    b = r.json()
    assert b["n"] == 5 and [p["transaction_id"] for p in b["predictions"]] == [f"b{i}" for i in range(5)]


def test_degraded_mode_uses_fallback(client):
    scorer = client.app.state.scorer
    scorer.force_fallback = True
    try:
        r = client.post("/predict", json=make_tx())
        assert r.status_code == 200 and r.json()["model_used"] == "fallback_logreg"
        assert client.get("/health").json()["status"] == "degraded"
    finally:
        scorer.force_fallback = False


def test_503_when_no_scorer(client):
    saved = client.app.state.scorer
    client.app.state.scorer = None
    try:
        assert client.post("/predict", json=make_tx()).status_code == 503
        assert client.get("/health").status_code == 503
    finally:
        client.app.state.scorer = saved


def test_metrics_endpoint(client):
    m = client.get("/metrics").json()
    assert m["requests_total"] > 0 and "p95" in m["latency_ms"]


def test_batch_cli(tmp_path):
    from serving.predict_batch import main
    rows = [make_tx(transaction_id=f"r{i}") for i in range(4)]
    rows[2]["Amount"] = -10                        # invalid -> REJECTED, not dropped
    rows[3]["V1"] = "oops"                         # non-numeric -> REJECTED
    pd.DataFrame(rows).to_csv(tmp_path / "in.csv", index=False)
    rc = main(["--input", str(tmp_path / "in.csv"), "--output", str(tmp_path / "out.csv")])
    assert rc == 0
    out = pd.read_csv(tmp_path / "out.csv")
    assert list(out.record_id) == ["r0", "r1", "r2", "r3"]
    assert list(out.status) == ["SCORED", "SCORED", "REJECTED", "REJECTED"]
    assert math.isnan(out.fraud_probability[2])
