"""Production-style batch scoring CLI.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

Usage
-----
    python -m serving.predict_batch --input data/sample_unseen.csv \
        --output outputs/scored.csv [--id-col transaction_id] [--chunk-size 50000] [--drift]

Behaviour
---------
* Streams the input in chunks (bounded memory) and scores each chunk vectorised.
* Rows that fail validation (missing Time/Amount, non-numeric, NaN/Inf, negative
  amount, |V|>1000, >14 missing V's) are NOT scored; they are written with
  status=REJECTED and a reason so that nothing is silently dropped.
* Every output row carries the record id (from --id-col, or the input row number).
* Logs progress and final throughput (records / second); exit code 0 on success,
  2 on bad arguments / unreadable input.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from serving.model_service import FraudScorer
from serving.schemas import AMOUNT_MAX, MAX_MISSING_V, V_ABS_MAX
from src import config

log = logging.getLogger("predict_batch")


def validate_chunk(df: pd.DataFrame) -> pd.Series:
    """Return a per-row rejection reason ('' when the row is valid). Fully vectorised."""
    reason = pd.Series("", index=df.index, dtype=object)
    num = df[config.RAW_FEATURES].apply(pd.to_numeric, errors="coerce")
    raw_present = df[config.RAW_FEATURES].notna()
    non_numeric = (num.isna() & raw_present).any(axis=1)
    reason[non_numeric] = "non_numeric_value"
    inf = np.isinf(num.to_numpy()).any(axis=1)
    reason[(reason == "") & inf] = "infinite_value"
    req_missing = num[[config.TIME_COL, config.AMOUNT_COL]].isna().any(axis=1)
    reason[(reason == "") & req_missing] = "missing_required_field(Time/Amount)"
    bad_amt = (num[config.AMOUNT_COL] < 0) | (num[config.AMOUNT_COL] > AMOUNT_MAX)
    reason[(reason == "") & bad_amt] = "amount_out_of_bounds"
    bad_t = num[config.TIME_COL] < 0
    reason[(reason == "") & bad_t] = "negative_time"
    v = num[config.PCA_FEATURES]
    reason[(reason == "") & (v.abs() > V_ABS_MAX).any(axis=1)] = "pca_feature_out_of_bounds"
    reason[(reason == "") & (v.isna().sum(axis=1) > MAX_MISSING_V)] = "too_many_missing_features"
    return reason, num


def run(input_path: Path, output_path: Path, id_col: str | None, chunk_size: int,
        drift: bool) -> dict:
    import os
    scorer = FraudScorer(n_threads=os.cpu_count())   # batch is throughput-bound: use all cores
    log.info("Model version %s, threshold %.4f, status=%s",
             scorer.version, scorer.threshold, scorer.status)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    totals = {"rows": 0, "scored": 0, "rejected": 0, "flagged": 0, "model_used": {}}
    t_start = time.perf_counter()
    scoring_seconds = 0.0
    first = True
    drift_sample = []
    for i, chunk in enumerate(pd.read_csv(input_path, chunksize=chunk_size, dtype=str)):
        missing_cols = [c for c in config.RAW_FEATURES if c not in chunk.columns]
        if missing_cols:
            raise ValueError(f"Input is missing required columns: {missing_cols}")
        ids = chunk[id_col] if id_col and id_col in chunk.columns else \
            pd.Series(np.arange(totals["rows"], totals["rows"] + len(chunk)), index=chunk.index)
        reason, num = validate_chunk(chunk)
        ok = reason == ""

        out = pd.DataFrame({"record_id": ids.values, "status": np.where(ok, "SCORED", "REJECTED"),
                            "reject_reason": reason.values, "fraud_probability": np.nan,
                            "is_fraud": pd.array([pd.NA] * len(chunk), dtype="boolean"),
                            "model_used": "", "warnings": ""}, index=chunk.index)
        if ok.any():
            t0 = time.perf_counter()
            res = scorer.score(num.loc[ok])
            scoring_seconds += time.perf_counter() - t0
            if res.probabilities is not None:
                out.loc[ok, "fraud_probability"] = res.probabilities
            out.loc[ok, "is_fraud"] = res.is_fraud
            out.loc[ok, "model_used"] = res.model_used
            out.loc[ok, "warnings"] = [";".join(w) for w in res.warnings]
            totals["model_used"][res.model_used] = totals["model_used"].get(res.model_used, 0) + int(ok.sum())
            totals["flagged"] += int(res.is_fraud.sum())
            if drift:
                drift_sample.append(num.loc[ok])
        out["model_version"] = scorer.version
        out.to_csv(output_path, mode="w" if first else "a", header=first, index=False)
        first = False
        totals["rows"] += len(chunk)
        totals["scored"] += int(ok.sum())
        totals["rejected"] += int((~ok).sum())
        log.info("chunk %d: %d rows (%d rejected) - cumulative %d", i, len(chunk),
                 int((~ok).sum()), totals["rows"])

    elapsed = time.perf_counter() - t_start
    totals["elapsed_s"] = round(elapsed, 3)
    totals["end_to_end_records_per_s"] = round(totals["rows"] / elapsed, 1) if elapsed else None
    totals["model_only_records_per_s"] = round(totals["scored"] / scoring_seconds, 1) if scoring_seconds else None
    if drift and drift_sample:
        from src.drift import drift_report
        ref = json.loads(config.REFERENCE_STATS_PATH.read_text())
        rep = drift_report(pd.concat(drift_sample), ref)
        totals["drift"] = {"n_alert": rep["n_alert"], "n_warn": rep["n_warn"],
                           "action": rep["action"],
                           "top_features": rep["features"][:5]}
    log.info("Done: %s", json.dumps({k: v for k, v in totals.items() if k != "drift"}))
    return totals


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser(description="Batch fraud scoring")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--id-col", default="transaction_id")
    ap.add_argument("--chunk-size", type=int, default=50_000)
    ap.add_argument("--drift", action="store_true", help="also run PSI/KS drift checks on the batch")
    ap.add_argument("--summary-json", type=Path, help="write run summary to this file")
    args = ap.parse_args(argv)
    if not args.input.exists():
        log.error("Input file not found: %s", args.input)
        return 2
    try:
        summary = run(args.input, args.output, args.id_col, args.chunk_size, args.drift)
    except ValueError as exc:
        log.error("Invalid input: %s", exc)
        return 2
    if args.summary_json:
        args.summary_json.write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
