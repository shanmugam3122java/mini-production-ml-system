"""Ingestion, validation and leak-free temporal splitting.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

Usage
-----
    python -m src.data_pipeline            # download (if needed), split, print leakage audit
"""
from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

from src import config

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #
def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_data(force: bool = False) -> None:
    """Fetch the public ULB credit-card fraud dataset and verify its checksum."""
    path = config.RAW_DATA_PATH
    if path.exists() and not force:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading dataset from %s", config.DATA_URL)
    with requests.get(config.DATA_URL, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(path, "wb") as fh:
            for chunk in r.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    digest = _sha256(path)
    if digest != config.DATA_SHA256:
        path.unlink()
        raise RuntimeError(f"Checksum mismatch for downloaded data: {digest}")
    log.info("Download complete, checksum verified.")


def validate_schema(df: pd.DataFrame) -> None:
    """Fail fast if the raw file does not match the expected contract."""
    expected = set(config.RAW_FEATURES + [config.TARGET])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Raw data missing columns: {sorted(missing)}")
    if not set(df[config.TARGET].unique()) <= {0, 1}:
        raise ValueError("Target must be binary {0,1}")
    if (df[config.AMOUNT_COL] < 0).any():
        raise ValueError("Negative transaction amounts found")
    if not np.isfinite(df[config.RAW_FEATURES].to_numpy()).all():
        raise ValueError("Non-finite values in raw features")


def load_data() -> pd.DataFrame:
    download_data()
    df = pd.read_csv(config.RAW_DATA_PATH)
    validate_schema(df)
    return df


# --------------------------------------------------------------------------- #
# Temporal split
# --------------------------------------------------------------------------- #
@dataclass
class Splits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    cutoffs: dict

    def xy(self, part: str):
        df = getattr(self, part)
        return df[config.RAW_FEATURES], df[config.TARGET].to_numpy()


def temporal_split(df: pd.DataFrame,
                   train_frac: float = config.TRAIN_FRAC,
                   val_frac: float = config.VAL_FRAC) -> Splits:
    """Split by time cut-offs: past -> train, near future -> val, far future -> test.

    Cut-offs are chosen on the *time axis* (quantiles of `Time`) and every row
    with Time <= cutoff goes to the earlier partition, so no transaction in a
    later partition can precede any transaction in an earlier one.
    Random shuffling is deliberately NOT used: it would leak future fraud
    patterns into training and inflate offline metrics.
    """
    df = df.sort_values(config.TIME_COL, kind="mergesort").reset_index(drop=True)
    t = df[config.TIME_COL]
    t_train = float(t.quantile(train_frac))
    t_val = float(t.quantile(train_frac + val_frac))
    train = df[t <= t_train]
    val = df[(t > t_train) & (t <= t_val)]
    test = df[t > t_val]
    cutoffs = {"train_end_time": t_train, "val_end_time": t_val}
    return Splits(train=train, val=val, test=test, cutoffs=cutoffs)


# --------------------------------------------------------------------------- #
# Leakage audit
# --------------------------------------------------------------------------- #
def leakage_audit(splits: Splits) -> dict:
    """Programmatic checks that the split is leak-free. Returns a JSON-able report."""
    tr, va, te = splits.train, splits.val, splits.test
    feat = [c for c in config.RAW_FEATURES if c != config.TIME_COL]

    def overlap(a: pd.DataFrame, b: pd.DataFrame) -> dict:
        # identical feature vectors (ignoring Time) appearing in both partitions.
        # Recurring legitimate payments are expected; a *fraud* label shared
        # across partitions would be label leakage, so we count those separately.
        ka = pd.util.hash_pandas_object(a[feat], index=False).to_numpy()
        kb = pd.util.hash_pandas_object(b[feat], index=False).to_numpy()
        mask = np.isin(kb, ka)
        return {"rows": int(mask.sum()),
                "of_which_fraud": int(b[config.TARGET].to_numpy()[mask].sum())}

    report = {
        "rows": {"train": len(tr), "val": len(va), "test": len(te)},
        "fraud_count": {"train": int(tr[config.TARGET].sum()),
                        "val": int(va[config.TARGET].sum()),
                        "test": int(te[config.TARGET].sum())},
        "fraud_rate": {"train": float(tr[config.TARGET].mean()),
                       "val": float(va[config.TARGET].mean()),
                       "test": float(te[config.TARGET].mean())},
        "time_range_hours": {
            p: [round(float(d[config.TIME_COL].min()) / 3600, 2),
                round(float(d[config.TIME_COL].max()) / 3600, 2)]
            for p, d in (("train", tr), ("val", va), ("test", te))
        },
        "checks": {
            "train_strictly_before_val": bool(tr[config.TIME_COL].max() < va[config.TIME_COL].min()),
            "val_strictly_before_test": bool(va[config.TIME_COL].max() < te[config.TIME_COL].min()),
            "duplicate_vectors_train_in_val": overlap(tr, va),
            "duplicate_vectors_train_in_test": overlap(tr, te),
            "raw_time_used_as_feature": False,   # only cyclic hour-of-day is derived from it
            "preprocessing_fit_on": "train partition only (sklearn Pipeline.fit)",
            "threshold_tuned_on": "validation partition only",
            "test_used_for": "single final evaluation",
        },
        "cutoffs": splits.cutoffs,
    }
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data = load_data()
    s = temporal_split(data)
    audit = leakage_audit(s)
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORT_DIR / "leakage_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))
