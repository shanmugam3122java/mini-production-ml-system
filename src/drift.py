"""Data / prediction drift monitoring: PSI and Kolmogorov-Smirnov against a training reference.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

At training time `build_reference_stats` stores, for every monitored feature,
(a) decile bin edges + reference proportions (for PSI) and
(b) 101 quantiles of the reference distribution (for an approximate KS test),
so the serving side never needs the raw training data.

Usage
-----
    python -m src.drift --input path/to/new_batch.csv      # check a scoring batch
    python -m src.drift --simulate                          # demo: test window + synthetic shifts
"""
from __future__ import annotations

import argparse
import json
import logging

import numpy as np
import pandas as pd
from scipy.stats import kstwo

from src import config

log = logging.getLogger("drift")
EPS = 1e-4
CALENDAR_FEATURES = {"hour_of_day"}
SCORE_BINS = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0000001]


def monitored_frame(X: pd.DataFrame) -> pd.DataFrame:
    """Raw features that are monitored; Time is replaced by hour-of-day."""
    out = X[[*config.PCA_FEATURES, config.AMOUNT_COL]].astype(float).copy()
    out["hour_of_day"] = (X[config.TIME_COL].astype(float) % 86_400) / 3600
    return out


def build_reference_stats(X_train_raw: pd.DataFrame, scores: np.ndarray | None = None) -> dict:
    M = monitored_frame(X_train_raw)
    feats = {}
    for c in M.columns:
        v = M[c].to_numpy()
        edges = np.unique(np.quantile(v, np.linspace(0, 1, 11)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(v, bins=edges)
        feats[c] = {
            "edges": [float(e) if np.isfinite(e) else (None if e < 0 else "inf") for e in edges],
            "proportions": (counts / counts.sum()).tolist(),
            "quantiles": np.quantile(v, np.linspace(0, 1, 101)).tolist(),
            "mean": float(v.mean()), "std": float(v.std()),
        }
    ref = {"features": feats, "n_reference": int(len(M))}
    if scores is not None:
        counts, _ = np.histogram(scores, bins=SCORE_BINS)
        ref["score"] = {"bins": SCORE_BINS, "proportions": (counts / counts.sum()).tolist(),
                        "alert_rate_reference": None}
    return ref


def _edges(raw_edges):
    return np.array([-np.inf if e is None else (np.inf if e == "inf" else e) for e in raw_edges])


def psi(ref_props, new_values, edges) -> float:
    """Population Stability Index = sum (a - e) * ln(a / e)."""
    counts, _ = np.histogram(new_values, bins=edges)
    a = np.clip(counts / max(counts.sum(), 1), EPS, None)
    e = np.clip(np.asarray(ref_props), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def ks_vs_quantiles(ref_quantiles, new_values) -> tuple[float, float]:
    """Approximate two-sample KS using the stored reference CDF (101 quantiles)."""
    q = np.asarray(ref_quantiles)
    x = np.sort(np.asarray(new_values, dtype=float))
    n = len(x)
    if n == 0:
        return 0.0, 1.0
    # reference CDF evaluated at new sample points (piece-wise linear between quantiles)
    probs = np.linspace(0, 1, 101)
    qu, idx = np.unique(q, return_index=True)
    f_ref = np.interp(x, qu, probs[idx], left=0.0, right=1.0)
    f_new_hi = np.arange(1, n + 1) / n
    f_new_lo = np.arange(0, n) / n
    d = float(max(np.max(np.abs(f_new_hi - f_ref)), np.max(np.abs(f_ref - f_new_lo))))
    p = float(kstwo.sf(d, n))
    return d, p


def status_for(psi_value: float) -> str:
    if psi_value >= config.PSI_ALERT:
        return "ALERT"
    if psi_value >= config.PSI_WARN:
        return "WARN"
    return "OK"


def drift_report(X_new_raw: pd.DataFrame, ref: dict, scores: np.ndarray | None = None) -> dict:
    M = monitored_frame(X_new_raw)
    rows = []
    for c, r in ref["features"].items():
        v = M[c].dropna().to_numpy()
        p = psi(r["proportions"], v, _edges(r["edges"]))
        d, pval = ks_vs_quantiles(r["quantiles"], v)
        rows.append({"feature": c, "psi": round(p, 4), "ks_stat": round(d, 4),
                     "ks_pvalue": pval, "status": status_for(p)})
    rows.sort(key=lambda r: r["psi"], reverse=True)
    # hour_of_day is a calendar feature: its distribution depends on how many hours the
    # window covers, so it is reported for information but never counted towards alerts.
    for r in rows:
        if r["feature"] in CALENDAR_FEATURES and r["status"] != "OK":
            r["status"] = "INFO"
    out = {"n_rows": int(len(M)), "features": rows,
           "n_alert": sum(r["status"] == "ALERT" for r in rows),
           "n_warn": sum(r["status"] == "WARN" for r in rows)}
    if scores is not None and "score" in ref:
        out["score_psi"] = round(psi(ref["score"]["proportions"], scores, np.array(SCORE_BINS)), 4)
    # Policy: feature drift alone -> investigate; drift that reaches the model output -> retrain.
    # (Label-based performance decay is the other retrain trigger, monitored outside this job.)
    score_psi = out.get("score_psi")
    if score_psi is not None and score_psi >= config.PSI_ALERT:
        out["action"] = "RETRAIN"
    elif out["n_alert"] >= 3 or (score_psi is not None and score_psi >= config.PSI_WARN):
        out["action"] = "INVESTIGATE"
    elif out["n_alert"] or out["n_warn"]:
        out["action"] = "WATCH"
    else:
        out["action"] = "NONE"
    out["retrain_recommended"] = out["action"] == "RETRAIN"
    return out


def _simulate() -> dict:
    """Validate the monitor: a no-drift control, natural drift, and injected shifts.

    * Reference  = random 50 % of day 1 [0 h, 24 h).
    * Control    = the other 50 % of day 1 (same period, no drift)  -> must stay quiet.
    * Natural    = full day 2 [24 h, 48 h) - compares full 24 h windows so the
                   day/night mix is identical (partial windows are calendar-confounded).
    * Synthetic  = known shifts injected into the *control* window, so that any alert
                   can be attributed to the injected change only.
    """
    import joblib

    from src.data_pipeline import load_data
    model = joblib.load(config.MODEL_PATH)
    df = load_data()
    X = df[config.RAW_FEATURES]
    day1 = X[X[config.TIME_COL] < 86_400]
    day2 = X[X[config.TIME_COL] >= 86_400]
    ref_part = day1.sample(frac=0.5, random_state=config.RANDOM_STATE)
    control = day1.drop(ref_part.index)
    ref = build_reference_stats(ref_part, scores=model.predict_proba(ref_part)[:, 1])

    scenarios = {"Control: other half of day 1 (no drift)": control.copy(),
                 "Natural: day 2 vs day 1 (full 24 h)": day2.copy()}

    shifted = control.copy()
    shifted[config.AMOUNT_COL] *= 1.8                       # e.g. inflation / new merchant mix
    scenarios["Injected: Amount x1.8"] = shifted

    shifted2 = control.copy()
    rng = np.random.default_rng(0)
    for c in ("V4", "V11", "V14"):                         # upstream PCA/encoding change
        shifted2[c] = shifted2[c] + 0.5 * shifted2[c].std() + rng.normal(0, 0.05, len(shifted2))
    scenarios["Injected: V4, V11, V14 +0.5 sd"] = shifted2

    results = {}
    for name, Xs in scenarios.items():
        sc = model.predict_proba(Xs)[:, 1]
        r = drift_report(Xs, ref, scores=sc)
        r["alerted_features"] = [f["feature"] for f in r["features"] if f["status"] == "ALERT"]
        results[name] = r
        log.info("%-45s alerts=%d %s warns=%d score_psi=%.3f action=%s",
                 name, r["n_alert"], r["alerted_features"], r["n_warn"],
                 r.get("score_psi", float("nan")), r["action"])
    return results


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", help="CSV with raw feature columns to compare against the reference")
    ap.add_argument("--simulate", action="store_true", help="run built-in drift scenarios")
    ap.add_argument("--output", default=str(config.REPORT_DIR / "drift_report.json"))
    args = ap.parse_args()
    if args.simulate:
        out = _simulate()
    elif args.input:
        ref = json.loads(config.REFERENCE_STATS_PATH.read_text())
        out = drift_report(pd.read_csv(args.input), ref)
    else:
        ap.error("pass --input FILE or --simulate")
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=2)
    log.info("Drift report written to %s", args.output)


if __name__ == "__main__":
    main()
