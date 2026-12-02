"""Shared pytest fixtures.  Author: Shanmuga Velan V (BITS ID: 2025EM1200120)"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402

requires_artifacts = pytest.mark.skipif(
    not (config.MODEL_PATH.exists() and config.METADATA_PATH.exists()),
    reason="model artifacts not built - run `python -m src.train` first")


def make_tx(**overrides) -> dict:
    """A realistic legitimate-looking transaction (all V's near 0)."""
    tx = {"transaction_id": "t-1", "Time": 50_000.0, "Amount": 42.5}
    tx.update({f"V{i}": 0.1 for i in range(1, 29)})
    tx.update(overrides)
    return tx


@pytest.fixture
def tx():
    return make_tx()
