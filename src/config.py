"""Central configuration for the mini production ML system.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)
Course : Machine Learning Model Engineering - Graded Assignment 1

All paths, feature lists, split ratios and business-cost assumptions live here
so that training, serving and monitoring code share a single source of truth.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
ARTIFACT_DIR = ROOT_DIR / "artifacts"
REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

RAW_DATA_PATH = DATA_DIR / "creditcard.csv"
DATA_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
DATA_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"

MODEL_PATH = ARTIFACT_DIR / "fraud_model.joblib"          # primary: preprocessing + LightGBM
FALLBACK_MODEL_PATH = ARTIFACT_DIR / "fallback_logreg.joblib"  # secondary: preprocessing + LogReg
METADATA_PATH = ARTIFACT_DIR / "model_metadata.json"
REFERENCE_STATS_PATH = ARTIFACT_DIR / "reference_stats.json"

# --------------------------------------------------------------------------- #
# Schema
# --------------------------------------------------------------------------- #
TARGET = "Class"
TIME_COL = "Time"            # seconds elapsed since the first transaction in the dump
AMOUNT_COL = "Amount"
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = [TIME_COL, *PCA_FEATURES, AMOUNT_COL]   # what a client sends to the API

# --------------------------------------------------------------------------- #
# Temporal split (fractions of the time-ordered stream)
# --------------------------------------------------------------------------- #
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20             # remainder (0.20) is the held-out test window

RANDOM_STATE = 42

# --------------------------------------------------------------------------- #
# Business cost model (used for threshold selection and reporting)
#   * a missed fraud (FN) costs the bank the transaction amount (charge-back)
#   * a false alarm (FP) costs a manual review + customer friction
#   * a caught fraud (TP) still costs the review
# --------------------------------------------------------------------------- #
REVIEW_COST = 5.0           # currency units per alerted transaction
MIN_FN_COST = 10.0          # floor: even a tiny fraud carries handling overhead

# --------------------------------------------------------------------------- #
# Monitoring thresholds
# --------------------------------------------------------------------------- #
PSI_WARN = 0.10
PSI_ALERT = 0.25
KS_PVALUE_ALERT = 0.01
