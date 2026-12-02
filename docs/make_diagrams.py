"""Draws the system architecture and data-flow diagrams used in the report / README.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

    python docs/make_diagrams.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent

C_OFF = "#e8eef7"   # offline/training
C_ART = "#fdf2e0"   # artifacts
C_ON = "#fbe9e7"    # online serving
C_MON = "#e8f5e9"   # monitoring
EDGE = "#37474f"


def box(ax, x, y, w, h, text, fc, fs=8.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
                                fc=fc, ec=EDGE, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, label=None, style="-|>", ls="-", color=EDGE):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
                                 lw=1.1, color=color, linestyle=ls))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.012, label, ha="center", va="bottom",
                fontsize=6.6, color="#455a64", style="italic")


def lane(ax, y, h, title, fc):
    ax.add_patch(FancyBboxPatch((0.005, y), 0.99, h, boxstyle="round,pad=0,rounding_size=0.01",
                                fc=fc, ec="none", alpha=0.45))
    ax.text(0.012, y + h - 0.012, title, fontsize=8, fontweight="bold", va="top", color="#263238")


def architecture():
    fig, ax = plt.subplots(figsize=(10.5, 6.6))
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.axis("off")

    # lanes
    lane(ax, 0.72, 0.27, "OFFLINE TRAINING (src/)", C_OFF)
    lane(ax, 0.53, 0.18, "VERSIONED ARTIFACTS (artifacts/)", C_ART)
    lane(ax, 0.19, 0.33, "SERVING (serving/) - shared FraudScorer for online + batch", C_ON)
    lane(ax, 0.01, 0.17, "MONITORING & OPERATIONS", C_MON)

    # offline
    box(ax, 0.02, 0.79, 0.13, 0.12, "Public dataset\ncreditcard.csv\n(SHA-256 verified)", "white")
    box(ax, 0.19, 0.79, 0.15, 0.12, "data_pipeline.py\nschema check\ntemporal split 60/20/20\nleakage audit", "white")
    box(ax, 0.38, 0.79, 0.17, 0.12, "features.py\nhour sin/cos, log amount\nmedian impute (fit on train)", "white")
    box(ax, 0.59, 0.79, 0.17, 0.12, "train.py\nDummy | Rule | LogReg\nLightGBM imbalance grid\n(val PR-AUC)", "white")
    box(ax, 0.80, 0.79, 0.17, 0.12, "evaluate.py\ncost-optimal threshold (val)\nPR-AUC, F1, cost (test x1)", "white")
    for a, b in ((0.15, 0.19), (0.34, 0.38), (0.55, 0.59), (0.76, 0.80)):
        arrow(ax, a, 0.85, b, 0.85)

    # artifacts
    box(ax, 0.06, 0.555, 0.19, 0.09, "fraud_model.joblib\n(preprocessing + LightGBM)", "white")
    box(ax, 0.29, 0.555, 0.19, 0.09, "fallback_logreg.joblib\n(preprocessing + LogReg)", "white")
    box(ax, 0.52, 0.555, 0.19, 0.09, "model_metadata.json\nversion, thresholds, ranges,\nrule fallback", "white")
    box(ax, 0.75, 0.555, 0.21, 0.09, "reference_stats.json\nPSI bins + KS quantiles\n(train features, val scores)", "white")
    arrow(ax, 0.67, 0.79, 0.16, 0.645, "joblib.dump")
    arrow(ax, 0.67, 0.79, 0.385, 0.645)
    arrow(ax, 0.88, 0.79, 0.62, 0.645)
    arrow(ax, 0.88, 0.79, 0.86, 0.645)

    # serving
    box(ax, 0.02, 0.37, 0.12, 0.08, "Online client\n(JSON)", "white")
    box(ax, 0.02, 0.24, 0.12, 0.08, "Batch file\n(CSV)", "white")
    box(ax, 0.18, 0.355, 0.20, 0.11, "app.py  (FastAPI/uvicorn)\n/health /predict\n/predict/batch /metrics", "white", fs=7.8)
    box(ax, 0.18, 0.225, 0.20, 0.10, "predict_batch.py (CLI)\nchunked, vectorised,\nREJECTED rows kept", "white", fs=7.8)
    box(ax, 0.42, 0.355, 0.16, 0.11, "schemas.py\nPydantic contracts\n422 on malformed input", "white", fs=7.8)
    box(ax, 0.62, 0.215, 0.20, 0.25, "model_service.FraudScorer\n(loaded once at start-up)\n\n1. LightGBM primary\n2. LogReg fallback\n3. Rule fallback (V17)\n+ range / imputation warnings", "white", fs=7.6)
    box(ax, 0.855, 0.28, 0.12, 0.12, "Response\nprob, decision,\nmodel_used,\nwarnings", "white", fs=7.6)
    arrow(ax, 0.14, 0.41, 0.18, 0.41)
    arrow(ax, 0.14, 0.28, 0.18, 0.28)
    arrow(ax, 0.38, 0.41, 0.42, 0.41)
    arrow(ax, 0.58, 0.41, 0.62, 0.41, "valid")
    arrow(ax, 0.38, 0.275, 0.62, 0.30, "row validation")
    arrow(ax, 0.82, 0.34, 0.855, 0.34)
    arrow(ax, 0.40, 0.555, 0.69, 0.475, ls="--")
    arrow(ax, 0.16, 0.555, 0.65, 0.475, ls="--", label="joblib.load (once)")
    arrow(ax, 0.62, 0.555, 0.75, 0.475, ls="--")

    # monitoring
    box(ax, 0.04, 0.04, 0.20, 0.10, "Request logs + /metrics\nlatency p50/p95/p99,\n4xx/5xx, fallback counts", "white", fs=7.6)
    box(ax, 0.30, 0.04, 0.20, 0.10, "drift.py (daily job)\nPSI / KS vs reference_stats\n+ score-distribution PSI", "white", fs=7.6)
    box(ax, 0.56, 0.04, 0.18, 0.10, "Alerting\nPSI>0.25, p99>SLO,\nerror-rate, alert-rate", "white", fs=7.6)
    box(ax, 0.79, 0.04, 0.18, 0.10, "Retrain trigger\n+ shadow eval on\nlabelled feedback", "white", fs=7.6)
    arrow(ax, 0.24, 0.09, 0.30, 0.09)
    arrow(ax, 0.50, 0.09, 0.56, 0.09)
    arrow(ax, 0.74, 0.09, 0.80, 0.09)
    arrow(ax, 0.985, 0.12, 0.985, 0.79, ls=":")
    ax.text(0.975, 0.60, "retrain", fontsize=6.6, color="#455a64", style="italic", rotation=90, ha="right")

    fig.tight_layout()
    fig.savefig(OUT / "architecture.png", dpi=200)
    plt.close(fig)


def split_diagram():
    fig, ax = plt.subplots(figsize=(8.5, 1.5))
    ax.set_xlim(0, 48), ax.set_ylim(0, 1), ax.axis("off")
    parts = [(0, 33.44, "TRAIN  0-33.4 h  (170,888 tx, 360 fraud)\nfit preprocessing + model", C_OFF),
             (33.44, 40.35, "VAL 33.4-40.4 h\n(56,957 / 57)\nselect + threshold", C_ART),
             (40.35, 48, "TEST 40.4-48 h\n(56,962 / 75)\nscored once", C_ON)]
    for a, b, t, c in parts:
        ax.add_patch(FancyBboxPatch((a, 0.25), b - a, 0.55, boxstyle="round,pad=0,rounding_size=0.3",
                                    fc=c, ec=EDGE))
        ax.text((a + b) / 2, 0.525, t, ha="center", va="center", fontsize=7.5)
    ax.annotate("", xy=(48, 0.1), xytext=(0, 0.1), arrowprops=dict(arrowstyle="-|>", color=EDGE))
    ax.text(24, -0.08, "time (hours since first transaction)  -  no shuffling, strictly past -> future",
            ha="center", fontsize=7.5, color="#455a64")
    fig.tight_layout()
    fig.savefig(OUT / "temporal_split.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    split_diagram()
    print("diagrams written to", OUT)
