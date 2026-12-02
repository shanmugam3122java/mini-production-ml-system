"""Model loading and scoring, decoupled from the web layer.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

Used by both the FastAPI service (`serving/app.py`) and the batch CLI
(`serving/predict_batch.py`), so online and offline paths share one code path.

Graceful degradation chain
--------------------------
    primary LightGBM pipeline
        |  (artifact missing / load error / scoring exception)
        v
    fallback class-weighted Logistic Regression pipeline (own threshold)
        |  (also unavailable)
        v
    fallback single-feature rule (pure arithmetic, cannot fail on valid input)
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import config
from src.features import TransactionFeatures

log = logging.getLogger("model_service")


@dataclass
class ScoreResult:
    probabilities: np.ndarray | None     # None when only the rule fallback was used
    is_fraud: np.ndarray
    threshold: float
    model_used: str
    warnings: list[list[str]] = field(default_factory=list)


class FastLGBMPath:
    """Low-latency NumPy re-implementation of the *fitted* primary pipeline.

    The sklearn pipeline spends ~5 ms per single-row call on pandas/validation
    overhead, while the LightGBM booster itself needs ~0.1 ms. This path applies
    exactly the same fitted parameters (TransactionFeatures maths, the imputer's
    training medians, the trained booster) on a NumPy array. It is only enabled
    after a start-up self-check proves it reproduces `pipeline.predict_proba` on a
    probe batch (incl. missing values); otherwise the reference pipeline is used.
    """

    def __init__(self, pipeline, n_threads: int):
        pre = pipeline.named_steps["pre"]
        self.source = pipeline
        self.medians = pre.named_steps["impute"].statistics_.astype(float)
        self.booster = pipeline.named_steps["model"].booster_
        self.n_threads = n_threads
        self._v = slice(1, 29)
        self._t = config.RAW_FEATURES.index(config.TIME_COL)
        self._a = config.RAW_FEATURES.index(config.AMOUNT_COL)

    def engineer(self, arr: np.ndarray) -> np.ndarray:
        amount = np.clip(arr[:, self._a], 0, None)
        angle = 2 * np.pi * (arr[:, self._t] % 86_400.0) / 86_400.0
        eng = np.column_stack([arr[:, self._v], np.log1p(amount), np.sin(angle), np.cos(angle)])
        nan = np.isnan(eng)
        if nan.any():
            eng[nan] = np.take(self.medians, np.nonzero(nan)[1])
        return eng

    def predict(self, arr: np.ndarray) -> np.ndarray:
        return self.booster.predict(self.engineer(arr), num_threads=self.n_threads)

    def self_check(self, n: int = 256, tol: float = 1e-9) -> bool:
        rng = np.random.default_rng(0)
        probe = np.column_stack([rng.uniform(0, 172_800, n), rng.normal(0, 3, (n, 28)),
                                 rng.exponential(80, n)])
        probe[rng.uniform(size=probe.shape) < 0.05] = np.nan       # exercise imputation
        probe[:, [self._t, self._a]] = np.nan_to_num(probe[:, [self._t, self._a]], nan=1.0)
        ref = self.source.predict_proba(pd.DataFrame(probe, columns=config.RAW_FEATURES))[:, 1]
        return bool(np.max(np.abs(ref - self.predict(probe))) < tol)


class FraudScorer:
    def __init__(self, model_path: Path = config.MODEL_PATH,
                 fallback_path: Path = config.FALLBACK_MODEL_PATH,
                 metadata_path: Path = config.METADATA_PATH, n_threads: int | None = None):
        self.metadata = json.loads(Path(metadata_path).read_text())
        self.version = self.metadata["model_version"]
        self.threshold = float(self.metadata["threshold"])
        self.fallback_threshold = float(self.metadata["fallback_threshold"])
        self.rule = self.metadata["rule_fallback"]
        self.ranges = self.metadata["feature_ranges"]
        self.primary = self._safe_load(model_path, "primary")
        self.fallback = self._safe_load(fallback_path, "fallback")
        # Single-row requests are latency-bound: spinning up an OpenMP pool per call
        # costs more than it saves, so inference runs single-threaded per worker
        # (scale out with uvicorn workers instead). Override with FRAUD_N_THREADS.
        threads = n_threads or int(os.getenv("FRAUD_N_THREADS", "1"))
        self.fast = None
        if self.primary is not None:
            try:
                self.primary.named_steps["model"].set_params(n_jobs=threads)
                fast = FastLGBMPath(self.primary, threads)
                if os.getenv("FRAUD_DISABLE_FAST_PATH", "0") != "1" and fast.self_check():
                    self.fast = fast
                    log.info("Fast inference path enabled (parity check passed)")
                else:
                    log.warning("Fast path disabled - using reference sklearn pipeline")
            except Exception as exc:  # noqa: BLE001
                log.warning("Fast path unavailable (%s) - using reference pipeline", exc)
        # operational switch to force degradation (drills / incident response)
        self.force_fallback = os.getenv("FRAUD_FORCE_FALLBACK", "0") == "1"

    @staticmethod
    def _safe_load(path: Path, name: str):
        try:
            model = joblib.load(path)
            log.info("Loaded %s model from %s", name, path)
            return model
        except Exception as exc:  # noqa: BLE001 - any load failure must degrade, not crash
            log.error("Could not load %s model from %s: %s", name, path, exc)
            return None

    # ------------------------------------------------------------------ #
    def input_warnings(self, vals: np.ndarray) -> list[list[str]]:
        """Per-row warnings: imputed features and values outside the training range."""
        if not hasattr(self, "_lo"):
            self._lo = np.array([self.ranges[c][0] for c in config.RAW_FEATURES])
            self._hi = np.array([self.ranges[c][1] for c in config.RAW_FEATURES])
            self._lo[config.RAW_FEATURES.index(config.TIME_COL)] = -np.inf  # Time used mod 24 h
            self._hi[config.RAW_FEATURES.index(config.TIME_COL)] = np.inf
        warns: list[list[str]] = [[] for _ in range(len(vals))]
        na = np.isnan(vals)
        with np.errstate(invalid="ignore"):
            oor = (vals < self._lo) | (vals > self._hi)
        for i in np.flatnonzero(na.any(1) | oor.any(1)):
            if na[i].any():
                cols = [config.RAW_FEATURES[j] for j in np.flatnonzero(na[i])]
                warns[i].append(f"imputed_with_training_median: {','.join(cols)}")
            if oor[i].any():
                cols = [config.RAW_FEATURES[j] for j in np.flatnonzero(oor[i])]
                warns[i].append(f"outside_training_range: {','.join(cols)}")
        return warns

    def _rule_scores(self, df: pd.DataFrame) -> np.ndarray:
        # pure arithmetic on the engineered frame - no fitted state required
        eng = TransactionFeatures().fit(None).transform(df)
        x = eng[self.rule["feature"]].fillna(0.0)
        return self.rule["sign"] * x.to_numpy()

    def score(self, data: pd.DataFrame | np.ndarray) -> ScoreResult:
        """Vectorised scoring of raw rows (columns = config.RAW_FEATURES) with the degradation chain."""
        if isinstance(data, pd.DataFrame):
            arr = data.reindex(columns=config.RAW_FEATURES).to_numpy(dtype=float)
        else:
            arr = np.asarray(data, dtype=float)
        warns = self.input_warnings(arr)
        frame = lambda: pd.DataFrame(arr, columns=config.RAW_FEATURES)  # noqa: E731 - lazy

        if self.primary is not None and not self.force_fallback:
            try:
                if self.fast is not None and self.fast.source is self.primary:
                    p = self.fast.predict(arr)
                else:
                    p = self.primary.predict_proba(frame())[:, 1]
                return ScoreResult(p, p >= self.threshold, self.threshold, "primary_lightgbm", warns)
            except Exception as exc:  # noqa: BLE001
                log.exception("Primary model scoring failed, falling back: %s", exc)

        if self.fallback is not None:
            try:
                p = self.fallback.predict_proba(frame())[:, 1]
                return ScoreResult(p, p >= self.fallback_threshold, self.fallback_threshold,
                                   "fallback_logreg", warns)
            except Exception as exc:  # noqa: BLE001
                log.exception("Fallback model scoring failed, using rule: %s", exc)

        s = self._rule_scores(frame())
        t = float(self.rule["threshold"])
        return ScoreResult(None, s >= t, t, "fallback_rule", warns)

    @property
    def status(self) -> str:
        if self.primary is not None and not self.force_fallback:
            return "ok"
        return "degraded"          # rule fallback always exists once metadata loaded
