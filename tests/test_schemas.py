"""Schema contract tests.  Author: Shanmuga Velan V (BITS ID: 2025EM1200120)"""
import math

import pytest
from pydantic import ValidationError

from serving.schemas import BatchRequest, Transaction
from tests.conftest import make_tx


def test_valid_transaction_parses(tx):
    t = Transaction(**tx)
    assert t.Amount == 42.5 and t.V14 == 0.1


@pytest.mark.parametrize("field,value", [
    ("Amount", -1.0),            # negative amount
    ("Amount", 1e9),             # beyond sanity bound
    ("Time", -5.0),              # negative time
    ("V3", 5_000.0),             # corrupted PCA value
    ("Amount", math.nan),        # NaN
    ("V1", math.inf),            # Inf
    ("Amount", "abc"),           # wrong type
])
def test_bad_values_rejected(field, value):
    with pytest.raises(ValidationError):
        Transaction(**make_tx(**{field: value}))


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        Transaction(**make_tx(amount=10))          # typo: lowercase


def test_missing_required_rejected():
    tx = make_tx()
    del tx["Amount"]
    with pytest.raises(ValidationError):
        Transaction(**tx)


def test_some_missing_v_allowed():
    tx = make_tx()
    for i in range(1, 11):
        tx[f"V{i}"] = None
    assert Transaction(**tx).V1 is None


def test_too_many_missing_v_rejected():
    tx = make_tx()
    for i in range(1, 16):
        del tx[f"V{i}"]
    with pytest.raises(ValidationError):
        Transaction(**tx)


def test_batch_limits():
    with pytest.raises(ValidationError):
        BatchRequest(transactions=[])
    with pytest.raises(ValidationError):
        BatchRequest(transactions=[make_tx()] * 1001)
    assert len(BatchRequest(transactions=[make_tx()] * 3).transactions) == 3
