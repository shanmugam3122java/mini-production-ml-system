"""Inference-integrity, feature and drift tests.  Author: Shanmuga Velan V (BITS ID: 2025EM1200120)"""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_pipeline import temporal_split
from src.drift import build_reference_stats, drift_report, psi
from src.features import TransactionFeatures
from tests.conftest import make_tx, requires_artifacts


def _frame(rows):
    return pd.DataFrame(rows, columns=config.RAW_FEATURES).astype(float)


# ---------------------------------------------------------------- features ---
def test_feature_transform_is_stateless_and_cyclic():
    f = TransactionFeatures().fit(None)
    a = f.transform(_frame([make_tx(Time=3600.0)]))
    b = f.transform(_frame([make_tx(Time=3600.0 + 86_400)]))   # same hour next day
    pd.testing.assert_frame_equal(a, b)
    assert "Time" not in a.columns and "log_amount" in a.columns


# ------------------------------------------------------------------- split ---
def test_temporal_split_has_no_time_overlap():
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame({c: rng.normal(size=n) for c in config.PCA_FEATURES})
    df["Time"] = rng.uniform(0, 1e5, n)
    df["Amount"] = rng.exponential(50, n)
    df["Class"] = (rng.uniform(size=n) < 0.05).astype(int)
    s = temporal_split(df)
    assert s.train.Time.max() < s.val.Time.min()
    assert s.val.Time.max() < s.test.Time.min()
    assert len(s.train) + len(s.val) + len(s.test) == n


# ------------------------------------------------------------------- drift ---
def test_psi_zero_for_identical_and_large_for_shift():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({c: rng.normal(size=5000) for c in config.PCA_FEATURES})
    X["Time"] = rng.uniform(0, 86_400, 5000)
    X["Amount"] = rng.exponential(50, 5000)
    ref = build_reference_stats(X)
    same = drift_report(X, ref)
    assert same["n_alert"] == 0
    shifted = X.copy()
    shifted["V1"] += 2.0
    rep = drift_report(shifted, ref)
    top = rep["features"][0]
    assert top["feature"] == "V1" and top["status"] == "ALERT" and top["ks_pvalue"] < 0.01
    assert psi([0.5, 0.5], np.array([0.1, 0.9]), np.array([-np.inf, 0.5, np.inf])) < 1e-6


# --------------------------------------------------------------- artifacts ---
@requires_artifacts
def test_artifact_roundtrip_and_determinism():
    model = joblib.load(config.MODEL_PATH)
    X = _frame([make_tx(), make_tx(V14=-12.0, V17=-15.0, V12=-10.0, V10=-8.0, Amount=1.0)])
    p1 = model.predict_proba(X)[:, 1]
    p2 = model.predict_proba(X)[:, 1]
    assert np.allclose(p1, p2)
    assert np.all((p1 >= 0) & (p1 <= 1))
    assert p1[1] > p1[0], "strong fraud signature should score higher than a benign row"


@requires_artifacts
def test_scorer_handles_missing_and_outliers():
    from serving.model_service import FraudScorer
    s = FraudScorer()
    rows = [make_tx(), make_tx(V1=None, V2=None), make_tx(Amount=9_000_000.0, V5=900.0)]
    res = s.score(pd.DataFrame(rows))
    assert res.model_used == "primary_lightgbm"
    assert np.isfinite(res.probabilities).all()
    assert any("imputed" in w for w in res.warnings[1])
    assert any("outside_training_range" in w for w in res.warnings[2])
    assert res.warnings[0] == []


@requires_artifacts
def test_fallback_chain(monkeypatch):
    from serving.model_service import FraudScorer
    s = FraudScorer()
    X = pd.DataFrame([make_tx()])

    class Boom:
        def predict_proba(self, X):
            raise RuntimeError("simulated model failure")

    s.primary = Boom()
    assert s.score(X).model_used == "fallback_logreg"
    s.fallback = Boom()
    r = s.score(X)
    assert r.model_used == "fallback_rule" and r.probabilities is None


@requires_artifacts
def test_metadata_contract():
    m = json.loads(config.METADATA_PATH.read_text())
    for key in ("model_version", "threshold", "fallback_threshold", "raw_features", "feature_ranges"):
        assert key in m
    assert m["raw_features"] == config.RAW_FEATURES
    assert 0 < m["threshold"] < 1


@requires_artifacts
def test_fast_path_matches_reference_pipeline():
    """The optimised NumPy path must be numerically identical to the sklearn pipeline."""
    from serving.model_service import FraudScorer
    s = FraudScorer()
    assert s.fast is not None, "fast path should pass its start-up self-check"
    rng = np.random.default_rng(3)
    n = 500
    arr = np.column_stack([rng.uniform(0, 2e5, n), rng.normal(0, 4, (n, 28)), rng.exponential(100, n)])
    arr[rng.uniform(size=arr.shape) < 0.1] = np.nan
    arr[:, 0] = np.nan_to_num(arr[:, 0], nan=10.0)
    arr[:, -1] = np.nan_to_num(arr[:, -1], nan=10.0)
    ref = s.primary.predict_proba(_frame(arr))[:, 1]
    assert np.allclose(ref, s.fast.predict(arr), atol=1e-12, rtol=0)


@requires_artifacts
def test_fast_path_can_be_disabled(monkeypatch):
    from serving.model_service import FraudScorer
    monkeypatch.setenv("FRAUD_DISABLE_FAST_PATH", "1")
    s = FraudScorer()
    assert s.fast is None
    assert s.score(pd.DataFrame([make_tx()])).model_used == "primary_lightgbm"
