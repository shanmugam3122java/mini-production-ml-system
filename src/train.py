"""Train baselines + LightGBM, tune the decision threshold, evaluate, and export artifacts.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

Usage
-----
    python -m src.train

Protocol (strictly leak-free)
-----------------------------
1. Temporal split  : train = first 60 % of the time axis, val = next 20 %, test = last 20 %.
2. Preprocessing   : fitted inside sklearn Pipelines on TRAIN only.
3. Model selection : hyper-parameters / imbalance strategy chosen by PR-AUC on VAL.
4. Threshold       : chosen on VAL by minimising expected business cost.
5. Test            : touched exactly once for the final report.
"""
from __future__ import annotations

import json
import logging
import platform
import time
from datetime import datetime, timezone

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src import config, evaluate
from src.data_pipeline import leakage_audit, load_data, temporal_split
from src.drift import build_reference_stats
from src.features import engineered_feature_names, linear_preprocessor, tree_preprocessor

log = logging.getLogger("train")


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
class SingleFeatureRule:
    """Interpretable heuristic: score = sign * (one engineered feature).

    The feature and its direction are picked on TRAIN as the single column with
    the highest PR-AUC - i.e. the 'one rule an analyst would write'.
    """

    def fit(self, X_eng: np.ndarray, y, names):
        best = (-1.0, None, None)
        for j, n in enumerate(names):
            for sign in (1, -1):
                ap = average_precision_score(y, sign * X_eng[:, j])
                if ap > best[0]:
                    best = (ap, j, sign)
        self.train_ap_, self.col_, self.sign_ = best
        self.name_ = names[self.col_]
        return self

    def score(self, X_eng):
        return self.sign_ * X_eng[:, self.col_]


def lgbm_search(Xtr, ytr, Xva, yva):
    """Small grid over capacity x imbalance strategy, early-stopped on val PR-AUC."""
    neg_pos = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    grid = []
    for spw_name, spw in [("none (1)", 1.0), ("moderate (10)", 10.0),
                          ("sqrt ratio (%.0f)" % np.sqrt(neg_pos), float(np.sqrt(neg_pos))),
                          ("full ratio (%.0f)" % neg_pos, neg_pos)]:
        for leaves in (15, 31):
            grid.append({"scale_pos_weight": spw, "spw_name": spw_name, "num_leaves": leaves})

    results, best = [], None
    for g in grid:
        clf = lgb.LGBMClassifier(
            n_estimators=1000, learning_rate=0.05, num_leaves=g["num_leaves"],
            min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=1.0, scale_pos_weight=g["scale_pos_weight"],
            random_state=config.RANDOM_STATE, n_jobs=-1, verbose=-1)
        t0 = time.perf_counter()
        clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
                callbacks=[lgb.early_stopping(50, verbose=False)])
        val_ap = average_precision_score(yva, clf.predict_proba(Xva)[:, 1])
        row = {"imbalance_strategy": g["spw_name"], "num_leaves": g["num_leaves"],
               "best_iteration": int(clf.best_iteration_ or clf.n_estimators),
               "val_pr_auc": float(val_ap), "fit_seconds": round(time.perf_counter() - t0, 2)}
        results.append(row)
        log.info("LGBM %s", row)
        if best is None or val_ap > best[0]:
            best = (val_ap, clf, row)
    return best[1], best[2], results


def split_ablation(df: pd.DataFrame, params: dict) -> dict:
    """Show how a naive *random* stratified split inflates the offline estimate."""
    tr, rest = train_test_split(df, test_size=0.4, stratify=df[config.TARGET],
                                random_state=config.RANDOM_STATE)
    _, te = train_test_split(rest, test_size=0.5, stratify=rest[config.TARGET],
                             random_state=config.RANDOM_STATE)
    pipe = Pipeline([("pre", tree_preprocessor()), ("model", lgb.LGBMClassifier(**params))])
    pipe.fit(tr[config.RAW_FEATURES], tr[config.TARGET])
    s = pipe.predict_proba(te[config.RAW_FEATURES])[:, 1]
    return {"random_split_test_pr_auc": float(average_precision_score(te[config.TARGET], s))}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config.ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()
    splits = temporal_split(df)
    audit = leakage_audit(splits)
    log.info("Split sizes: %s  fraud: %s", audit["rows"], audit["fraud_count"])

    Xtr_raw, ytr = splits.xy("train")
    Xva_raw, yva = splits.xy("val")
    Xte_raw, yte = splits.xy("test")
    amt_va = Xva_raw[config.AMOUNT_COL].to_numpy()
    amt_te = Xte_raw[config.AMOUNT_COL].to_numpy()
    names = engineered_feature_names()

    # ---- shared tree preprocessing, fitted on TRAIN only -------------------
    tree_pre = tree_preprocessor().fit(Xtr_raw, ytr)
    Xtr, Xva, Xte = (tree_pre.transform(x) for x in (Xtr_raw, Xva_raw, Xte_raw))

    models_val, models_test, details = {}, {}, {}

    # ---- Baseline 0: dummy prior ------------------------------------------
    dummy = DummyClassifier(strategy="prior").fit(Xtr, ytr)
    models_val["Dummy (prior)"] = dummy.predict_proba(Xva)[:, 1]
    models_test["Dummy (prior)"] = dummy.predict_proba(Xte)[:, 1]

    # ---- Baseline 1: interpretable single-feature rule ---------------------
    rule = SingleFeatureRule().fit(Xtr, ytr, names)
    models_val["Rule: single-feature"] = rule.score(Xva)
    models_test["Rule: single-feature"] = rule.score(Xte)
    details["rule"] = {"feature": rule.name_, "direction": "high" if rule.sign_ > 0 else "low",
                       "train_pr_auc": rule.train_ap_}
    log.info("Rule baseline uses %s (%s)", rule.name_, details["rule"]["direction"])

    # ---- Baseline 2: class-weighted logistic regression --------------------
    best_lr = None
    lr_search = []
    for C in (0.01, 0.1, 1.0):
        pipe = Pipeline([("pre", linear_preprocessor()),
                         ("model", LogisticRegression(C=C, class_weight="balanced",
                                                      max_iter=2000))])
        pipe.fit(Xtr_raw, ytr)
        ap = average_precision_score(yva, pipe.predict_proba(Xva_raw)[:, 1])
        lr_search.append({"C": C, "val_pr_auc": float(ap)})
        if best_lr is None or ap > best_lr[0]:
            best_lr = (ap, pipe, C)
    lr_pipe = best_lr[1]
    details["logreg"] = {"search": lr_search, "chosen_C": best_lr[2]}
    models_val["Logistic Regression"] = lr_pipe.predict_proba(Xva_raw)[:, 1]
    models_test["Logistic Regression"] = lr_pipe.predict_proba(Xte_raw)[:, 1]

    # ---- Main model: LightGBM with imbalance-strategy search ----------------
    lgbm, best_row, lgbm_grid = lgbm_search(Xtr, ytr, Xva, yva)
    details["lightgbm"] = {"search": lgbm_grid, "chosen": best_row}
    fraud_pipe = Pipeline([("pre", tree_pre), ("model", lgbm)])
    models_val["LightGBM"] = fraud_pipe.predict_proba(Xva_raw)[:, 1]
    models_test["LightGBM"] = fraud_pipe.predict_proba(Xte_raw)[:, 1]

    # ---- Thresholds: cost-optimal on VAL, then applied to TEST --------------
    results = {}
    thresholds = {}
    for name in models_val:
        if name == "Dummy (prior)":
            t = 1.0      # a prior-only model can only 'flag nothing' sensibly
        else:
            t, grid, costs = evaluate.select_threshold(yva, models_val[name], amt_va)
            if name == "LightGBM":
                evaluate.plot_cost_curve(grid, costs, t,
                                         evaluate.business_cost(yva, np.zeros_like(yva), amt_va)["no_model_cost"],
                                         config.FIGURE_DIR / "cost_curve_val.png")
        thresholds[name] = t
        results[name] = {
            "val": evaluate.classification_report_dict(yva, models_val[name], t, amt_va),
            "test": evaluate.classification_report_dict(yte, models_test[name], t, amt_te),
        }
        lo, hi = evaluate.bootstrap_pr_auc(yte, models_test[name], n_boot=300)
        results[name]["test"]["pr_auc_ci95"] = [lo, hi]
        log.info("%-22s val AP=%.3f  test AP=%.3f [%.3f, %.3f]  test F1=%.3f  savings=%.1f%%",
                 name, results[name]["val"]["pr_auc"], results[name]["test"]["pr_auc"], lo, hi,
                 results[name]["test"]["f1"], results[name]["test"]["savings_vs_no_model_pct"])

    # also report LightGBM at the F1-optimal VAL threshold for comparison
    from sklearn.metrics import precision_recall_curve
    p, r, th = precision_recall_curve(yva, models_val["LightGBM"])
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    t_f1 = float(th[np.argmax(f1)])
    results["LightGBM @ F1-optimal threshold"] = {
        "test": evaluate.classification_report_dict(yte, models_test["LightGBM"], t_f1, amt_te)}

    # ---- Split ablation ----------------------------------------------------
    lgb_params = {k: v for k, v in lgbm.get_params().items()}
    lgb_params["n_estimators"] = best_row["best_iteration"]
    ablation = split_ablation(df, lgb_params)
    ablation["temporal_split_test_pr_auc"] = results["LightGBM"]["test"]["pr_auc"]
    log.info("Split ablation: %s", ablation)

    # ---- Figures -----------------------------------------------------------
    evaluate.plot_pr_curves(yte, models_test, config.FIGURE_DIR / "pr_curves_test.png")
    evaluate.plot_confusion(results["LightGBM"]["test"]["confusion"],
                            config.FIGURE_DIR / "confusion_lgbm_test.png",
                            "LightGBM - test window")
    evaluate.plot_feature_importance(names, lgbm.booster_.feature_importance("gain"),
                                     config.FIGURE_DIR / "feature_importance.png")
    evaluate.plot_score_distribution(yte, models_test["LightGBM"], thresholds["LightGBM"],
                                     config.FIGURE_DIR / "score_distribution_test.png")

    # ---- Artifacts ---------------------------------------------------------
    joblib.dump(fraud_pipe, config.MODEL_PATH, compress=3)
    # The fallback carries its own cost-optimal threshold.
    joblib.dump(lr_pipe, config.FALLBACK_MODEL_PATH, compress=3)

    ref = build_reference_stats(Xtr_raw, scores=models_val["LightGBM"])
    config.REFERENCE_STATS_PATH.write_text(json.dumps(ref, indent=2))

    version = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    metadata = {
        "model_name": "fraud-lightgbm",
        "model_version": version,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "author": "Shanmuga Velan V (2025EM1200120)",
        "data_sha256": config.DATA_SHA256,
        "split_cutoffs": splits.cutoffs,
        "raw_features": config.RAW_FEATURES,
        "engineered_features": names,
        "threshold": thresholds["LightGBM"],
        "fallback_threshold": thresholds["Logistic Regression"],
        "rule_fallback": {"feature": rule.name_, "sign": int(rule.sign_),
                          "threshold": float(thresholds["Rule: single-feature"])},
        "training_prior": float(ytr.mean()),
        "feature_ranges": {c: [float(Xtr_raw[c].min()), float(Xtr_raw[c].max())]
                           for c in config.RAW_FEATURES},
        "lightgbm": best_row,
        "test_metrics": {k: results["LightGBM"]["test"][k]
                         for k in ("pr_auc", "roc_auc", "precision", "recall", "f1",
                                   "recall_at_p80", "savings_vs_no_model_pct")},
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "lightgbm": lgb.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    config.METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    report = {"leakage_audit": audit, "models": results, "details": details,
              "thresholds": thresholds, "split_ablation": ablation}
    (config.REPORT_DIR / "leakage_audit.json").write_text(json.dumps(audit, indent=2))
    (config.REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2))
    log.info("Artifacts written to %s", config.ARTIFACT_DIR)


if __name__ == "__main__":
    main()
