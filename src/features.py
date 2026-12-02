"""Preprocessing pipeline builders (fitted on the training partition only).

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

The same `TransactionFeatures` transformer is embedded inside every serialized
model artifact, so training and serving apply *identical* feature logic
(no training/serving skew).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src import config

SECONDS_PER_DAY = 86_400.0


class TransactionFeatures(BaseEstimator, TransformerMixin):
    """Stateless feature engineering on raw transaction columns.

    * Raw `Time` (monotonic seconds since dump start) is NOT used directly:
      under a temporal split it would be pure extrapolation and acts as a
      leakage-prone proxy for the partition. We keep only the cyclic
      hour-of-day signal (sin/cos encoded).
    * `Amount` is heavy-tailed -> log1p transform.
    * V1..V28 are passed through (already PCA-anonymised by the data provider).
    """

    def fit(self, X, y=None):
        self.feature_names_out_ = np.array(
            [*config.PCA_FEATURES, "log_amount", "hour_sin", "hour_cos"], dtype=object)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=config.RAW_FEATURES) if not isinstance(X, pd.DataFrame) else X
        out = X[config.PCA_FEATURES].astype(float).copy()
        amount = X[config.AMOUNT_COL].astype(float).clip(lower=0)
        out["log_amount"] = np.log1p(amount)
        seconds_of_day = X[config.TIME_COL].astype(float) % SECONDS_PER_DAY
        angle = 2 * np.pi * seconds_of_day / SECONDS_PER_DAY
        out["hour_sin"] = np.sin(angle)
        out["hour_cos"] = np.cos(angle)
        return out

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip each column to [q_low, q_high] quantiles learned on the training data.

    Protects linear models from extreme outliers at inference time.
    """

    def __init__(self, q_low: float = 0.0005, q_high: float = 0.9995):
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(arr, self.q_low, axis=0)
        self.high_ = np.nanquantile(arr, self.q_high, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


def tree_preprocessor() -> Pipeline:
    """Feature engineering + median imputation (trees need no scaling)."""
    return Pipeline([
        ("features", TransactionFeatures()),
        ("impute", SimpleImputer(strategy="median")),
    ])


def linear_preprocessor() -> Pipeline:
    """Feature engineering + imputation + outlier clipping + standardisation."""
    return Pipeline([
        ("features", TransactionFeatures()),
        ("impute", SimpleImputer(strategy="median")),
        ("clip", QuantileClipper()),
        ("scale", StandardScaler()),
    ])


def engineered_feature_names() -> list[str]:
    return [*config.PCA_FEATURES, "log_amount", "hour_sin", "hour_cos"]
