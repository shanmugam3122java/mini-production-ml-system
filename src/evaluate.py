"""Metric calculation, business-cost analysis, threshold selection and plots.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

Why not accuracy?  With 0.13-0.21 % fraud, a model that never flags anything
is 99.8 % "accurate" and worthless. We therefore report:
  * PR-AUC (average precision)  - threshold-free ranking quality under skew
  * Precision / Recall / F1 at the operating threshold, F1-macro
  * Recall @ Precision >= 0.80   - "how much fraud can we catch if 4 out of 5
                                    alerts must be real?"
  * Expected business cost        - review cost of alerts + amount lost on misses
ROC-AUC is shown for completeness only; it is optimistic under heavy skew.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

from src import config  # noqa: E402

PALETTE = {"Dummy (prior)": "#9e9e9e", "Rule: single-feature": "#e0a040",
           "Logistic Regression": "#4a7fc1", "LightGBM": "#c0392b"}


# --------------------------------------------------------------------------- #
# Business cost
# --------------------------------------------------------------------------- #
def fn_costs(amounts: np.ndarray) -> np.ndarray:
    return np.maximum(np.asarray(amounts, dtype=float), config.MIN_FN_COST)


def business_cost(y_true, y_pred, amounts) -> dict:
    """Cost = review cost for every alert + amount lost for every missed fraud."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    loss_fn = fn_costs(amounts)[y_true & ~y_pred].sum()
    review = config.REVIEW_COST * y_pred.sum()
    no_model = fn_costs(amounts)[y_true].sum()          # flag nothing: lose every fraud
    total = loss_fn + review
    return {"total_cost": float(total), "missed_fraud_loss": float(loss_fn),
            "review_cost": float(review), "no_model_cost": float(no_model),
            "savings_vs_no_model_pct": float(100 * (1 - total / no_model)) if no_model else 0.0}


def select_threshold(y_true, scores, amounts, grid: np.ndarray | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """Pick the score threshold minimising expected business cost (on validation)."""
    if grid is None:
        grid = np.unique(np.quantile(scores, np.linspace(0.90, 1.0, 2001)))
    y = np.asarray(y_true).astype(bool)
    fnc = fn_costs(amounts)
    order = np.argsort(scores)
    s_sorted, y_sorted, c_sorted = scores[order], y[order], fnc[order]
    # cumulative sums let us evaluate every threshold in O(n log n)
    cum_fn = np.concatenate([[0], np.cumsum(c_sorted * y_sorted)])
    costs = []
    for t in grid:
        k = np.searchsorted(s_sorted, t, side="left")       # rows below t are not alerted
        n_alert = len(scores) - k
        costs.append(cum_fn[k] + config.REVIEW_COST * n_alert)
    costs = np.asarray(costs)
    best = int(np.argmin(costs))
    return float(grid[best]), grid, costs


def recall_at_precision(y_true, scores, min_precision: float = 0.80) -> float:
    p, r, _ = precision_recall_curve(y_true, scores)
    ok = p >= min_precision
    return float(r[ok].max()) if ok.any() else 0.0


def classification_report_dict(y_true, scores, threshold: float, amounts) -> dict:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "recall_at_p80": recall_at_precision(y_true, scores, 0.80),
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "alerts": int(y_pred.sum()),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    if np.all((scores >= 0) & (scores <= 1)):
        out["brier"] = float(brier_score_loss(y_true, scores))
    out.update(business_cost(y_true, y_pred, amounts))
    return out


def bootstrap_pr_auc(y_true, scores, n_boot: int = 500, seed: int = config.RANDOM_STATE) -> tuple[float, float]:
    """95 % percentile bootstrap CI for PR-AUC (small positive counts -> wide CIs)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_true[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y_true[idx], scores[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)


def plot_pr_curves(y_true, model_scores: dict, path, title="Precision-Recall curves (test window)"):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for name, s in model_scores.items():
        if np.ptp(s) == 0:          # constant scorer (dummy) == the prevalence line below
            continue
        p, r, _ = precision_recall_curve(y_true, s)
        ap = average_precision_score(y_true, s)
        ax.plot(r, p, label=f"{name} (AP={ap:.3f})", color=PALETTE.get(name), lw=2)
    ax.axhline(np.mean(y_true), ls="--", color="#777", lw=1,
               label=f"Dummy prior = prevalence (AP={np.mean(y_true):.3f})")
    ax.set_xlabel("Recall"), ax.set_ylabel("Precision"), ax.set_title(title)
    ax.set_xlim(0, 1), ax.set_ylim(0, 1.02)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout(), fig.savefig(path, dpi=160), plt.close(fig)


def plot_cost_curve(grid, costs, best_t, no_model_cost, path):
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(grid, costs, color=PALETTE["LightGBM"], lw=2, label="Expected cost (validation)")
    ax.axhline(no_model_cost, ls="--", color="#777", lw=1, label="No model (all fraud lost)")
    ax.axvline(best_t, ls=":", color="k", lw=1.2, label=f"Chosen threshold = {best_t:.3f}")
    ax.set_xscale("log")
    ax.set_xlabel("Score threshold (log scale)"), ax.set_ylabel("Cost (currency units)")
    ax.set_title("Cost-optimal threshold selection on the validation window")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout(), fig.savefig(path, dpi=160), plt.close(fig)


def plot_confusion(cm: dict, path, title):
    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(np.log1p(mat), cmap="Blues")
    for (i, j), v in np.ndenumerate(mat):
        ax.text(j, i, f"{v:,}", ha="center", va="center",
                color="white" if np.log1p(v) > np.log1p(mat).max() / 2 else "black", fontsize=11)
    ax.set_xticks([0, 1], ["Pred legit", "Pred fraud"]), ax.set_yticks([0, 1], ["Legit", "Fraud"])
    ax.set_title(title, fontsize=10)
    fig.tight_layout(), fig.savefig(path, dpi=160), plt.close(fig)


def plot_feature_importance(names, importances, path, top: int = 15):
    order = np.argsort(importances)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    ax.barh(np.array(names)[order], np.asarray(importances)[order], color=PALETTE["LightGBM"])
    ax.set_xlabel("Total gain"), ax.set_title(f"LightGBM feature importance (top {top})")
    _style(ax)
    fig.tight_layout(), fig.savefig(path, dpi=160), plt.close(fig)


def plot_score_distribution(y_true, scores, threshold, path):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    bins = np.logspace(-6, 0, 60)
    s = np.clip(scores, 1e-6, 1)
    ax.hist(s[y_true == 0], bins=bins, alpha=0.6, density=True, label="Legit", color="#4a7fc1")
    ax.hist(s[y_true == 1], bins=bins, alpha=0.7, density=True, label="Fraud", color="#c0392b")
    ax.axvline(threshold, color="k", ls=":", label="Threshold")
    ax.set_xscale("log"), ax.set_xlabel("Model score"), ax.set_ylabel("Density")
    ax.set_title("Score separation on the test window")
    ax.legend(fontsize=8, frameon=False)
    _style(ax)
    fig.tight_layout(), fig.savefig(path, dpi=160), plt.close(fig)
