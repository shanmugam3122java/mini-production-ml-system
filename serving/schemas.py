"""Pydantic request / response contracts for the fraud-scoring API.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

Validation policy
-----------------
* Unknown fields              -> 422 (catches client typos such as "amount").
* NaN / +-Inf                 -> 422 (never silently scored).
* Amount < 0 or > 1e7         -> 422 (physically impossible / corrupted).
* |V_k| > 1000                -> 422 (training range is roughly +-120; 1000 = corruption).
* V_k missing (null/omitted)  -> accepted, imputed with the training median, warning returned.
* > 14 of 28 V_k missing      -> 422 (too little signal to score responsibly).
* Value outside training range but within sanity bounds -> scored + warning.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

V_ABS_MAX = 1_000.0
AMOUNT_MAX = 10_000_000.0
MAX_MISSING_V = 14
MAX_BATCH = 1_000


class _TransactionBase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, populate_by_name=True)

    transaction_id: Optional[str] = Field(
        default=None, min_length=1, max_length=64,
        description="Client-side record id, echoed back in the response.")
    Time: float = Field(..., ge=0, description="Seconds since the reference start of the stream.")
    Amount: float = Field(..., ge=0, le=AMOUNT_MAX, description="Transaction amount.")

    @model_validator(mode="after")
    def _too_many_missing(self):
        missing = [k for k in _V_FIELDS if getattr(self, k) is None]
        if len(missing) > MAX_MISSING_V:
            raise ValueError(
                f"{len(missing)} of 28 PCA features are missing (max allowed {MAX_MISSING_V})")
        return self


_V_FIELDS = [f"V{i}" for i in range(1, 29)]

Transaction = create_model(
    "Transaction",
    __base__=_TransactionBase,
    **{v: (Optional[float], Field(default=None, ge=-V_ABS_MAX, le=V_ABS_MAX))
       for v in _V_FIELDS},
)
Transaction.__doc__ = "A single card transaction (raw, un-engineered features)."


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    transactions: list[Transaction] = Field(..., min_length=1, max_length=MAX_BATCH)  # type: ignore[valid-type]


class Prediction(BaseModel):
    transaction_id: Optional[str]
    fraud_probability: Optional[float] = Field(
        description="Model score in [0,1]; null when only the rule fallback was available.")
    is_fraud: bool
    decision: Literal["APPROVE", "REVIEW"]
    threshold: float
    model_used: Literal["primary_lightgbm", "fallback_logreg", "fallback_rule"]
    warnings: list[str] = []


class PredictResponse(Prediction):
    model_version: str
    latency_ms: float


class BatchResponse(BaseModel):
    model_version: str
    n: int
    n_flagged: int
    latency_ms: float
    predictions: list[Prediction]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    primary_loaded: bool
    fallback_loaded: bool
    model_version: Optional[str]
    uptime_s: float


class ErrorResponse(BaseModel):
    error: str
    detail: object = None
    request_id: Optional[str] = None
