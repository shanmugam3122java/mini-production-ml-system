"""FastAPI online-scoring service for card-fraud detection.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

Run
---
    uvicorn serving.app:app --host 0.0.0.0 --port 8000

Endpoints
---------
    GET  /health          liveness + readiness (model loaded? degraded?)
    GET  /metadata        model version, threshold, training metrics
    GET  /metrics         rolling operational metrics (latency percentiles, errors, fallbacks)
    POST /predict         score one transaction
    POST /predict/batch   score up to 1000 transactions in one call

Error contract
--------------
    422  payload fails schema validation (structured `detail` list)
    503  no scorer could be initialised (artifacts/metadata missing)
    500  unexpected server error (request id returned for log correlation)
"""
from __future__ import annotations

import logging
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.model_service import FraudScorer
from serving.schemas import (BatchRequest, BatchResponse, ErrorResponse, HealthResponse,
                             Prediction, PredictResponse, Transaction)
from src import config

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("fraud_api")


class OpsMetrics:
    """Tiny in-process metrics store (would be Prometheus counters/histograms in prod)."""

    def __init__(self, window: int = 5000):
        self.latencies_ms: deque[float] = deque(maxlen=window)
        self.counts: Counter = Counter()
        self.started = time.time()

    def snapshot(self) -> dict:
        lat = np.array(self.latencies_ms) if self.latencies_ms else np.array([0.0])
        return {
            "uptime_s": round(time.time() - self.started, 1),
            "requests_total": self.counts["requests"],
            "status_counts": {k: v for k, v in self.counts.items() if k.startswith("http_")},
            "model_used_counts": {k: v for k, v in self.counts.items() if k.startswith("model_")},
            "transactions_scored": self.counts["scored"],
            "transactions_flagged": self.counts["flagged"],
            "latency_ms": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95)),
                           "p99": float(np.percentile(lat, 99)), "window": len(self.latencies_ms)},
        }


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Model loading happens ONCE at start-up, never per request.
    try:
        app.state.scorer = FraudScorer()
        log.info("Scorer ready: version=%s status=%s", app.state.scorer.version, app.state.scorer.status)
    except Exception as exc:  # noqa: BLE001
        log.error("Scorer could not be initialised: %s", exc)
        app.state.scorer = None
    app.state.ops = OpsMetrics()
    yield


app = FastAPI(title="Card Fraud Scoring API", version="1.0.0", lifespan=lifespan,
              description="Mini production ML system - BITS Pilani MLME Assignment 1 "
                          "(Shanmuga Velan V, 2025EM1200120)")


# --------------------------------------------------------------------------- #
# Middleware & error handlers
# --------------------------------------------------------------------------- #
@app.middleware("http")
async def timing_and_request_id(request: Request, call_next):
    rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
    request.state.request_id = rid
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # noqa: BLE001
        log.exception("Unhandled error request_id=%s", rid)
        response = JSONResponse(status_code=500, content=ErrorResponse(
            error="internal_error", request_id=rid).model_dump())
    dt = (time.perf_counter() - t0) * 1000
    ops: OpsMetrics = request.app.state.ops
    ops.counts["requests"] += 1
    ops.counts[f"http_{response.status_code}"] += 1
    if request.url.path.startswith("/predict"):
        ops.latencies_ms.append(dt)
    response.headers["X-Request-ID"] = rid
    response.headers["X-Process-Time-ms"] = f"{dt:.3f}"
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    errors = [{"loc": list(e.get("loc", [])), "msg": e.get("msg"), "type": e.get("type")}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content=ErrorResponse(
        error="invalid_payload", detail=errors,
        request_id=getattr(request.state, "request_id", None)).model_dump())


def _scorer_or_503(request: Request):
    scorer = request.app.state.scorer
    if scorer is None:
        return None, JSONResponse(status_code=503, content=ErrorResponse(
            error="model_unavailable", detail="No scorer could be initialised; check artifacts.",
            request_id=request.state.request_id).model_dump())
    return scorer, None


def _to_array(txs: list) -> np.ndarray:
    """Validated Pydantic objects -> (n, 30) float array in training column order (None -> NaN)."""
    return np.array([[np.nan if (v := getattr(t, c)) is None else v for c in config.RAW_FEATURES]
                     for t in txs], dtype=float)


def _predictions(txs: list, scorer: FraudScorer, ops: OpsMetrics) -> list[Prediction]:
    res = scorer.score(_to_array(txs))
    ops.counts[f"model_{res.model_used}"] += len(txs)
    ops.counts["scored"] += len(txs)
    ops.counts["flagged"] += int(res.is_fraud.sum())
    out = []
    for i, t in enumerate(txs):
        flag = bool(res.is_fraud[i])
        out.append(Prediction(
            transaction_id=t.transaction_id,
            fraud_probability=None if res.probabilities is None else round(float(res.probabilities[i]), 6),
            is_fraud=flag, decision="REVIEW" if flag else "APPROVE",
            threshold=round(res.threshold, 6), model_used=res.model_used,
            warnings=res.warnings[i]))
    return out


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    s: FraudScorer | None = request.app.state.scorer
    ops: OpsMetrics = request.app.state.ops
    if s is None:
        return JSONResponse(status_code=503, content=HealthResponse(
            status="unavailable", primary_loaded=False, fallback_loaded=False,
            model_version=None, uptime_s=time.time() - ops.started).model_dump())
    return HealthResponse(status=s.status, primary_loaded=s.primary is not None,
                          fallback_loaded=s.fallback is not None, model_version=s.version,
                          uptime_s=round(time.time() - ops.started, 1))


@app.get("/metadata")
def metadata(request: Request):
    scorer, err = _scorer_or_503(request)
    if err:
        return err
    m = scorer.metadata
    return {k: m[k] for k in ("model_name", "model_version", "trained_at_utc", "threshold",
                              "fallback_threshold", "raw_features", "test_metrics", "versions")}


@app.get("/metrics")
def metrics(request: Request):
    return request.app.state.ops.snapshot()


@app.post("/predict", response_model=PredictResponse,
          responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
def predict(tx: Transaction, request: Request):  # type: ignore[valid-type]
    t0 = time.perf_counter()
    scorer, err = _scorer_or_503(request)
    if err:
        return err
    pred = _predictions([tx], scorer, request.app.state.ops)[0]
    return PredictResponse(**pred.model_dump(), model_version=scorer.version,
                           latency_ms=round((time.perf_counter() - t0) * 1000, 3))


@app.post("/predict/batch", response_model=BatchResponse,
          responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
def predict_batch(req: BatchRequest, request: Request):
    t0 = time.perf_counter()
    scorer, err = _scorer_or_503(request)
    if err:
        return err
    preds = _predictions(req.transactions, scorer, request.app.state.ops)
    return BatchResponse(model_version=scorer.version, n=len(preds),
                         n_flagged=sum(p.is_fraud for p in preds), predictions=preds,
                         latency_ms=round((time.perf_counter() - t0) * 1000, 3))
