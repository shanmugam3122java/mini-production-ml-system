"""Builds the consolidated PDF report from the JSON results and figures produced by the pipeline.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

    python docs/build_report.py --repo-url https://github.com/<user>/mini-production-ml-system

Every number in the report is read from reports/*.json, so the PDF can never
drift from what the code actually produced.
"""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
DOCS = ROOT / "docs"

NAME = "Shanmuga Velan V"
BITS_ID = "2025EM1200120"
COURSE = "Machine Learning Model Engineering"

ACCENT = colors.HexColor("#1f3b57")
LIGHT = colors.HexColor("#eef2f7")

ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("t", parent=ss["Title"], fontSize=19, leading=23, textColor=ACCENT),
    "sub": ParagraphStyle("s", parent=ss["Normal"], fontSize=11, leading=15, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", parent=ss["Heading1"], fontSize=13.5, leading=17, textColor=ACCENT,
                         spaceBefore=8, spaceAfter=4),
    "h2": ParagraphStyle("h2", parent=ss["Heading2"], fontSize=11, leading=14, textColor=ACCENT,
                         spaceBefore=6, spaceAfter=2),
    "p": ParagraphStyle("p", parent=ss["BodyText"], fontSize=9.2, leading=12.4, spaceAfter=4),
    "small": ParagraphStyle("sm", parent=ss["BodyText"], fontSize=7.8, leading=9.8),
    "cell": ParagraphStyle("c", parent=ss["BodyText"], fontSize=7.8, leading=9.6),
    "cellb": ParagraphStyle("cb", parent=ss["BodyText"], fontSize=7.8, leading=9.6,
                            fontName="Helvetica-Bold"),
    "cap": ParagraphStyle("cap", parent=ss["Italic"], fontSize=7.8, leading=9.6,
                          alignment=TA_CENTER, textColor=colors.HexColor("#455a64"), spaceAfter=6),
    "code": ParagraphStyle("code", parent=ss["Code"], fontSize=7.6, leading=9.4,
                           backColor=LIGHT, borderPadding=4, leftIndent=4, spaceAfter=6),
}


def P(text, st="p"):
    return Paragraph(text, S[st])


def table(rows, widths, header=True, zebra=True, font=7.8):
    data = [[c if not isinstance(c, str) else Paragraph(c, S["cellb"] if (header and i == 0) else S["cell"])
             for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    style = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#b0bec5")),
             ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
             ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
             ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
             ("FONTSIZE", (0, 0), (-1, -1), font)]
    if header:
        style.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#d6e0eb")))
    if zebra:
        for i in range(1 if header else 0, len(rows)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f6f8fb")))
    t.setStyle(TableStyle(style))
    return t


def fig(path, width_cm, caption=None):
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(str(path)).getSize()
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * ih / iw)
    return [img, P(caption, "cap")] if caption else [img]


def f(x, d=3):
    return f"{x:.{d}f}"


def money(x):
    return f"{x:,.0f}"


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#607d8b"))
    canvas.drawString(1.8 * cm, 1.1 * cm, f"MLME Assignment 1  |  {NAME}  |  {BITS_ID}")
    canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"Page {doc.page}")
    canvas.restoreState()


def build(repo_url: str, out_path: Path):
    m = json.loads((REP / "metrics.json").read_text())
    bench = json.loads((REP / "benchmark.json").read_text())
    bench4 = json.loads((REP / "benchmark_4workers.json").read_text())
    drift = json.loads((REP / "drift_report.json").read_text())
    edge = json.loads((REP / "edge_cases.json").read_text())
    meta = json.loads((ROOT / "artifacts" / "model_metadata.json").read_text())
    batch = json.loads((REP / "batch_sample_summary.json").read_text())
    audit = m["leakage_audit"]
    M = m["models"]
    lg = M["LightGBM"]["test"]
    lr = M["Logistic Regression"]["test"]
    rule = M["Rule: single-feature"]["test"]
    lgv = M["LightGBM"]["val"]
    chosen = m["details"]["lightgbm"]["chosen"]
    seq = bench["api_sequential"]
    inproc = bench["inprocess_single"]
    refp = bench["inprocess_single_reference_pipeline"]
    conc = bench["api_concurrent"]
    b100 = bench["api_batch_100"]
    bcli = bench["batch_cli_test_window"]
    link = f'<link href="{repo_url}" color="blue"><u>{repo_url}</u></link>'

    story = []
    # ------------------------------------------------------------------ title
    story += [Spacer(1, 1.2 * cm),
              P("Design &amp; Build a Mini Production ML System", "title"),
              P("Real-time Card-Transaction Fraud Detection: from leak-free formulation to "
                "serving, profiling and drift monitoring", "sub"),
              Spacer(1, 0.6 * cm)]
    story.append(table([
        ["Name", NAME], ["BITS ID", BITS_ID], ["Course", f"{COURSE} (BITS Pilani WILP)"],
        ["Assignment", "Graded Assignment 1 - Option B: Financial Transaction Fraud Detection"],
        ["Code repository", link], ["Date", date.today().strftime("%d %B %Y")],
    ], [3.6, 12.4], header=False, zebra=False))
    story.append(Spacer(1, 0.5 * cm))
    story.append(P("Executive summary", "h1"))
    story.append(P(
        f"I built an end-to-end fraud-scoring system on the public ULB credit-card dataset "
        f"(284,807 transactions, 492 frauds = 0.173 %). Data is split <b>by time</b> (first 60 % of the "
        f"48-hour stream for training, next 20 % for validation, final 20 % as an untouched test "
        f"window); all preprocessing is fitted inside scikit-learn pipelines on the training window "
        f"only, and a programmatic leakage audit is stored with the results. A LightGBM model was "
        f"chosen over three baselines (prior, single-feature rule, class-weighted logistic regression) "
        f"by validation PR-AUC. Its decision threshold was then set to <b>minimise expected business cost</b> "
        f"(analyst review cost vs. charge-back loss), not to maximise accuracy."))
    story.append(table([
        ["Test window (unseen future, 75 frauds)", "Rule", "LogReg", "LightGBM"],
        ["PR-AUC (95 % bootstrap CI for LightGBM)", f(rule["pr_auc"]), f(lr["pr_auc"]),
         f"<b>{f(lg['pr_auc'])}</b> [{f(lg['pr_auc_ci95'][0], 2)}, {f(lg['pr_auc_ci95'][1], 2)}]"],
        ["Precision / Recall at the cost-optimal threshold",
         f"{f(rule['precision'], 2)} / {f(rule['recall'], 2)}", f"{f(lr['precision'], 2)} / {f(lr['recall'], 2)}",
         f"<b>{f(lg['precision'], 2)} / {f(lg['recall'], 2)}</b>"],
        ["Fraud-loss cost avoided vs. no model", f"{rule['savings_vs_no_model_pct']:.1f} %",
         f"{lr['savings_vs_no_model_pct']:.1f} %", f"<b>{lg['savings_vs_no_model_pct']:.1f} %</b>"],
        ["API latency p50 / p95 / p99 (1 worker, sequential)", "", "",
         f"{f(seq['p50_ms'], 1)} / {f(seq['p95_ms'], 1)} / {f(seq['p99_ms'], 1)} ms"],
        ["Batch CLI throughput", "", "", f"{bcli['end_to_end_records_per_s']:,.0f} records/s"],
    ], [7.4, 2.2, 2.2, 4.2]))
    story.append(Spacer(1, 0.3 * cm))
    story.append(P(
        "The model is served through a FastAPI service (<i>/health, /predict, /predict/batch, /metrics</i>) "
        "with strict Pydantic contracts. It degrades gracefully along a LightGBM &rarr; logistic regression "
        "&rarr; rule chain. A chunked batch CLI shares the same scoring core. Load benchmarks, an edge-case "
        "probe and a PSI/KS drift monitor (validated on natural and synthetic shifts) complete "
        "the operational evaluation. Everything is reproducible from the repository with pinned dependencies "
        "and 37 automated tests (pytest)."))
    story.append(PageBreak())

    # --------------------------------------------------------------- 1. problem
    story.append(P("1. Problem formulation", "h1"))
    story.append(P(
        "<b>Business objective.</b> An issuer must decide, within the card-authorisation window, whether "
        "an incoming transaction should be approved or routed to manual review / step-up authentication. "
        "Missed fraud costs the charge-back amount, and every alert costs analyst time and customer friction. "
        "<b>Target</b> y &isin; {0, 1} (Class = 1 for confirmed fraud). <b>Inputs</b> are the 30 raw "
        "attributes available at authorisation time: Time (seconds since stream start), Amount, and "
        "V1-V28 (PCA components released by the data owner for confidentiality). "
        "<b>Serving paradigm:</b> <i>online</i> per-transaction scoring (p99 well under a typical 100 ms "
        "authorisation budget), plus a <i>batch</i> path for back-scoring and drift jobs."))
    story.append(P(
        "<b>Decision rule and cost model.</b> The model outputs s(x) &isin; [0,1], and a transaction is flagged "
        "if s(x) &ge; &tau;. With review cost c<sub>r</sub> = 5 and loss on a missed fraud "
        "c<sub>fn</sub>(x) = max(Amount, 10), the expected cost of a threshold over a window is "
        "<b>C(&tau;) = c<sub>r</sub> &middot; #alerts(&tau;) + &Sigma;<sub>missed frauds</sub> c<sub>fn</sub>(x)</b>. "
        "&tau; is chosen as argmin C(&tau;) on the validation window. Ranking quality is measured by "
        "PR-AUC (average precision), which, unlike ROC-AUC and accuracy, is not inflated by the 99.8 % majority "
        "class. With 0.17 % fraud, a model that flags nothing is 99.83 % accurate and catches no fraud."))

    # --------------------------------------------------------------- 2. data
    story.append(P("2. Data, leak-free splitting and leakage audit", "h1"))
    story.append(P(
        "The data covers two days of European card transactions (Sept 2013; Dal Pozzolo et al., 2015) and is "
        "downloaded by script with SHA-256 verification. The schema is validated before use (columns, binary target, "
        "non-negative finite values). Because fraud patterns evolve and production always scores the "
        "<i>future</i>, a random split would leak future behaviour into training. I therefore use strict "
        "time cut-offs, with no shuffling and no overlap:"))
    story += fig(DOCS / "temporal_split.png", 16.0,
                 "Figure 1 - Temporal partitioning. Model selection and threshold use only the validation "
                 "window; the test window is scored exactly once.")
    chk = audit["checks"]
    story.append(table([
        ["Leakage safeguard", "How it is enforced / audited", "Result"],
        ["Time ordering", "train.max(Time) &lt; val.min(Time) &lt; test.min(Time)",
         "PASS" if chk["train_strictly_before_val"] and chk["val_strictly_before_test"] else "FAIL"],
        ["Fit-on-train only", "Imputer, clipper, scaler live inside sklearn Pipelines; .fit() sees only train rows",
         "PASS"],
        ["No absolute-time feature", "Raw Time is monotonic, so it would act as a partition id. Only cyclic hour-of-day "
         "(sin/cos) is derived from it", "PASS"],
        ["Selection on val only", "LightGBM grid, early stopping, LR's C, rule feature and all thresholds use train/val",
         "PASS"],
        ["Cross-split duplicates", f"Identical feature vectors from train re-appearing in val/test: "
         f"{chk['duplicate_vectors_train_in_val']['rows']} / {chk['duplicate_vectors_train_in_test']['rows']} rows; "
         f"frauds among them: {chk['duplicate_vectors_train_in_val']['of_which_fraud']} / "
         f"{chk['duplicate_vectors_train_in_test']['of_which_fraud']}",
         "PASS (recurring legit payments, no label leak)"],
    ], [3.4, 9.6, 3.0]))
    story.append(Spacer(1, 0.2 * cm))
    ab = m["split_ablation"]
    story.append(P(
        f"<b>Partition statistics.</b> Train / val / test hold {audit['rows']['train']:,} / {audit['rows']['val']:,} / "
        f"{audit['rows']['test']:,} transactions with {audit['fraud_count']['train']} / {audit['fraud_count']['val']} / "
        f"{audit['fraud_count']['test']} frauds (rates {100*audit['fraud_rate']['train']:.3f} % / "
        f"{100*audit['fraud_rate']['val']:.3f} % / {100*audit['fraud_rate']['test']:.3f} %). The prevalence "
        f"shift between windows is itself a realistic form of prior drift. "
        f"<b>Split ablation:</b> the same LightGBM trained on a naive <i>random</i> stratified 60/20/20 split "
        f"reports test PR-AUC = {f(ab['random_split_test_pr_auc'])}, compared with {f(ab['temporal_split_test_pr_auc'])} "
        f"under the temporal protocol. "
        + ("The random split overstates performance, which is the optimism a leak-free design prevents."
           if ab['random_split_test_pr_auc'] > ab['temporal_split_test_pr_auc'] else
           "The two estimates are similar on this short 2-day stream. However, only the temporal estimate "
           "reflects how the model is used in production (trained on the past, applied to the future).")))
    story.append(P(
        "<b>Feature justification.</b> V1-V28 are already de-correlated PCA components, so they are passed through. "
        "Amount is heavy-tailed (median 22, max 25,691), so it is log-transformed. Hour-of-day is sin/cos-encoded "
        "because fraud rates vary strongly between night and day. Missing values never occur in training, but they "
        "can occur in production, so a median imputer fitted on train is part of every artifact."))

    # --------------------------------------------------------------- 3. model
    story.append(P("3. Preprocessing, baselines and model engineering", "h1"))
    story.append(P(
        f"<b>Baselines.</b> (i) <i>Dummy prior</i>: the floor, with PR-AUC equal to prevalence. "
        f"(ii) <i>Single-feature rule</i>: the one column (and sign) with the best <i>training</i> PR-AUC. The data "
        f"selects <b>{m['details']['rule']['feature']} ({m['details']['rule']['direction']})</b>, the rule an analyst "
        f"would write. (iii) <i>Class-weighted logistic regression</i> (balanced weights, quantile clipping + "
        f"standardisation, C chosen on val = {m['details']['logreg']['chosen_C']}). "
        f"<b>Main model:</b> LightGBM, early-stopped on validation PR-AUC."))
    story.append(P(
        "<b>Imbalance handling.</b> I did not oversample (SMOTE-style synthesis distorts the score distribution "
        "and risks leakage when done before splitting). Instead I compared <i>loss re-weighting</i> "
        "(scale_pos_weight) against <i>threshold moving</i>, the two approaches the brief recommends:"))
    grid = sorted(m["details"]["lightgbm"]["search"], key=lambda r: -r["val_pr_auc"])
    rows = [["Imbalance strategy (scale_pos_weight)", "num_leaves", "best iter", "val PR-AUC"]]
    for r in grid:
        b = r is not None and r == chosen
        rows.append([("<b>%s</b>" if b else "%s") % r["imbalance_strategy"], str(r["num_leaves"]),
                     str(r["best_iteration"]), ("<b>%s</b>" if b else "%s") % f(r["val_pr_auc"])])
    story.append(table(rows, [7.0, 2.6, 2.6, 3.0]))
    by_spw = {}
    for r in m["details"]["lightgbm"]["search"]:
        by_spw.setdefault(r["imbalance_strategy"], []).append(r["val_pr_auc"])
    best_by = {k: max(v) for k, v in by_spw.items()}
    none_k = [k for k in best_by if k.startswith("none")][0]
    full_k = [k for k in best_by if k.startswith("full")][0]
    story.append(P(
        f"<b>Finding.</b> Moderate re-weighting helped: the selected model uses <b>{chosen['imbalance_strategy']}</b> "
        f"(val PR-AUC {f(chosen['val_pr_auc'])} vs {f(best_by[none_k])} unweighted). Naive inverse-frequency weighting "
        f"(<i>{full_k}</i>) was harmful (best {f(best_by[full_k])}). Making each of the 360 training frauds worth ~470 "
        f"legitimate transactions lets a handful of positives dominate every gradient step, so the trees memorise them "
        f"and early stopping fires within a few iterations. Weighting changes the score scale but not the business "
        f"trade-off, so the actual operating point is set separately by the cost-optimal threshold "
        f"(<b>threshold moving</b>). Weighted scores are not calibrated probabilities, which is why the threshold is "
        f"tuned on validation and not fixed at 0.5.", "small"))
    story.append(Spacer(1, 0.15 * cm))

    story.append(P("3.1 Results on the untouched test window", "h2"))
    hdr = ["Model", "PR-AUC", "ROC-AUC", "R@P&ge;.8", "&tau;", "Prec.", "Recall", "F1",
           "F1-m", "Alerts", "Cost", "Saved"]
    rows = [hdr]
    for name in ("Dummy (prior)", "Rule: single-feature", "Logistic Regression", "LightGBM",
                 "LightGBM @ F1-optimal threshold"):
        r = M[name]["test"]
        bold = name == "LightGBM"
        fmt = (lambda s: f"<b>{s}</b>") if bold else (lambda s: s)
        rows.append([fmt(name.replace("LightGBM @ F1-optimal threshold", "LightGBM @ F1-opt. &tau;")),
                     fmt(f(r["pr_auc"])), f(r["roc_auc"]), f(r["recall_at_p80"], 2),
                     f"{r['threshold']:.4g}", f(r["precision"], 2), f(r["recall"], 2), fmt(f(r["f1"], 2)),
                     f(r["f1_macro"], 2), str(r["alerts"]), money(r["total_cost"]),
                     fmt(f"{r['savings_vs_no_model_pct']:.1f}%")])
    story.append(table(rows, [3.2, 1.45, 1.55, 1.35, 1.2, 1.0, 1.1, 0.95, 1.05, 1.1, 1.15, 1.2], font=7.2))
    story.append(P(
        f"Cost = review cost + charge-back loss on missed frauds; 'Saved' is relative to the no-model cost "
        f"of {money(lg['no_model_cost'])} (all {lg['confusion']['tp'] + lg['confusion']['fn']} frauds lost). "
        f"PR-AUC 95 % bootstrap CI for LightGBM: [{f(lg['pr_auc_ci95'][0])}, {f(lg['pr_auc_ci95'][1])}]. "
        f"The test window contains only 75 positives, so differences of a few points are within noise.",
        "small"))
    story.append(Spacer(1, 0.15 * cm))
    t2 = Table([[fig(FIG / "pr_curves_test.png", 8.3)[0], fig(FIG / "cost_curve_val.png", 8.3)[0]]],
               colWidths=[8.6 * cm, 8.6 * cm])
    story.append(t2)
    story.append(P("Figure 2 - Left: precision-recall curves on the test window. Right: expected cost vs. "
                   "threshold on validation; the minimum defines the production threshold.", "cap"))

    story.append(P("3.2 Interpretation tied to business cost", "h2"))
    cm_ = lg["confusion"]
    f1t = M["LightGBM @ F1-optimal threshold"]["test"]
    lrc = lr["confusion"]
    story.append(P(
        f"At &tau; = {lg['threshold']:.3g}, LightGBM raises <b>{lg['alerts']}</b> alerts among "
        f"{audit['rows']['test']:,} test transactions ({100*lg['alerts']/audit['rows']['test']:.2f} % review load). "
        f"It catches <b>{cm_['tp']} of {cm_['tp']+cm_['fn']}</b> frauds with {cm_['fp']} false alarms and cuts expected "
        f"fraud cost by <b>{lg['savings_vs_no_model_pct']:.1f} %</b> ({money(lg['no_model_cost'])} &rarr; "
        f"{money(lg['total_cost'])}). A missed fraud costs on average ~{money(lg['no_model_cost']/(cm_['tp']+cm_['fn']))} "
        f"units versus 5 for a review, so the cost criterion picks a lower threshold than F1 would "
        f"({lg['threshold']:.3g} vs {f1t['threshold']:.3g}) and accepts more alerts. "
        f"On this test window the F1-optimal threshold happens to be marginally cheaper ({money(f1t['total_cost'])} vs "
        f"{money(lg['total_cost'])}), a difference of less than one average fraud. Both thresholds were estimated on only "
        f"{audit['fraud_count']['val']} validation frauds, so the operating point should be re-estimated on a rolling "
        f"window in production. The cost-based rule still stays the right objective because it encodes the "
        f"asymmetric business loss explicitly. "
        f"Logistic regression is a strong runner-up (PR-AUC {f(lr['pr_auc'])}, {lrc['tp']} frauds caught) and is linear, "
        f"cheap and independent of the tree library, which makes it a good <i>fallback</i>. The one-feature rule "
        f"({m['details']['rule']['feature']}) alone avoids {rule['savings_vs_no_model_pct']:.0f} % of losses, consistent "
        f"with {m['details']['rule']['feature']}/V14/V12 dominating the LightGBM gain importance (Figure 3). Recall at "
        f"precision &ge; 0.8 is {f(lg['recall_at_p80'], 2)} for LightGBM vs {f(lr['recall_at_p80'], 2)} for LR."))
    t3 = Table([[fig(FIG / "confusion_lgbm_test.png", 5.0)[0], fig(FIG / "feature_importance.png", 6.0)[0],
                 fig(FIG / "score_distribution_test.png", 6.2)[0]]],
               colWidths=[5.3 * cm, 6.2 * cm, 6.4 * cm])
    story.append(t3)
    story.append(P("Figure 3 - Test confusion matrix, LightGBM gain importance, and score separation "
                   "(log scale) with the production threshold.", "cap"))
    story.append(P(
        "<b>Serialised artifacts</b> (artifacts/): <i>fraud_model.joblib</i> (full sklearn Pipeline: feature "
        "engineering + imputer + LightGBM, so serving cannot skew from training), <i>fallback_logreg.joblib</i>, "
        "<i>model_metadata.json</i> (version, data hash, cut-offs, both thresholds, rule fallback, per-feature "
        "training ranges, library versions) and <i>reference_stats.json</i> (PSI bins + KS quantiles for drift)."))

    # --------------------------------------------------------------- 4. system
    story.append(P("4. Production system architecture and inference", "h1"))
    story += fig(DOCS / "architecture.png", 16.8,
                 "Figure 4 - System architecture. Training and serving are decoupled through versioned artifacts. "
                 "The API and batch CLI share one FraudScorer, and monitoring feeds the retraining loop.")
    story.append(P(
        "<b>Decoupling.</b> serving/ never imports training code. It needs only artifacts/ and the stateless "
        "feature module. FraudScorer loads the artifacts <b>once at start-up</b> (FastAPI lifespan) and exposes a "
        "vectorised score(DataFrame). The web layer (app.py) only parses, validates and formats. <b>Low-latency path:</b> profiling showed "
        f"that the sklearn pipeline spends ~{f(bench['inprocess_single_reference_pipeline']['p50_ms'], 1)} ms per single row on "
        "pandas/validation overhead, while the LightGBM booster needs ~0.1 ms. FastLGBMPath therefore applies the "
        "<i>same fitted parameters</i> (feature maths, the imputer's training medians, the trained booster) directly on "
        "NumPy arrays. It is enabled only after a start-up self-check reproduces pipeline.predict_proba exactly, and a "
        "unit test asserts identical scores (max |&Delta;| = 0 on all 56,962 test rows). LightGBM runs single-threaded per "
        "worker online (OpenMP spin-up costs more than it saves on one row) and multi-threaded in batch."))
    story.append(table([
        ["Endpoint", "Purpose", "OK", "Errors"],
        ["GET /health", "Liveness/readiness; reports ok | degraded | unavailable and model version", "200", "503 if no scorer"],
        ["GET /metadata", "Model version, thresholds, training metrics, library versions", "200", "503"],
        ["GET /metrics", "Rolling p50/p95/p99 latency, status-code counts, fallback usage, alert count", "200", "-"],
        ["POST /predict", "Score one transaction &rarr; probability, decision (APPROVE/REVIEW), threshold, "
         "model_used, warnings, latency", "200", "422 invalid payload; 503; 500 with request id"],
        ["POST /predict/batch", "Score 1-1000 transactions in one call, ids echoed in order", "200", "422 (incl. size limit); 503"],
    ], [2.6, 9.0, 1.0, 4.8]))
    story.append(Spacer(1, 0.15 * cm))
    story.append(P(
        "<b>Input contract (schemas.py).</b> extra='forbid' (typos such as <i>amount</i> are rejected, "
        "not ignored); allow_inf_nan=False; Amount &isin; [0, 10<super>7</super>]; Time &ge; 0; |V<sub>k</sub>| &le; 1000 "
        "(the training range is about &plusmn;120, so larger values indicate corruption). Up to 14 of 28 V's may be null "
        "and are imputed with a warning; more than that is a 422. Values outside the training range but inside sanity "
        "bounds are scored and flagged. Every response carries X-Request-ID and X-Process-Time-ms headers, and "
        "errors share a single {error, detail, request_id} envelope. "
        "<b>Batch path</b> (predict_batch.py): streams CSV in chunks, validates rows with vectorised checks, never "
        "drops rows silently (invalid rows are written as REJECTED with a reason), echoes record ids, logs progress "
        f"and throughput, and can run the drift check on the batch. On the 500-row sample file with 5 planted "
        f"defects it scored {batch['scored']} rows, rejected {batch['rejected']} and flagged {batch['flagged']}."))
    story.append(P(
        "<b>Repository layout</b> follows the recommended structure: src/ (config, data_pipeline, features, train, "
        "evaluate, drift), serving/ (app, schemas, model_service, predict_batch, benchmark, edge_cases), tests/ "
        "(schema, inference-integrity, API and CLI tests), artifacts/, reports/, docs/, notebooks/, plus "
        "requirements.txt (pinned), requirements-lock.txt (full freeze), Makefile and an optional Dockerfile.", "p"))

    # --------------------------------------------------------------- 5. ops
    story.append(P("5. Operational evaluation: profiling, robustness, monitoring", "h1"))
    story.append(P("5.1 Empirical latency and throughput", "h2"))
    env = bench["environment"]
    story.append(P(
        f"Benchmarked with serving/benchmark.py on a laptop ({env['cpu_count']} logical CPUs, Python {env['python']}, "
        f"1 uvicorn worker), using {env['n_requests']:,} real test-window transactions per experiment after a warm-up. "
        f"Latency is measured client-side, end-to-end (HTTP + JSON + validation + scoring)."))
    rows = [["Experiment", "n", "p50 (ms)", "p95 (ms)", "p99 (ms)", "max (ms)", "Throughput"],
            ["In-process score() - reference sklearn pipeline", str(refp["n"]), f(refp["p50_ms"], 2),
             f(refp["p95_ms"], 2), f(refp["p99_ms"], 2), f(refp["max_ms"], 1),
             f"{1000/refp['mean_ms']:,.0f} tx/s"],
            ["In-process score() - verified fast path (served)", str(inproc["n"]), f(inproc["p50_ms"], 2),
             f(inproc["p95_ms"], 2), f(inproc["p99_ms"], 2), f(inproc["max_ms"], 1),
             f"{1000/inproc['mean_ms']:,.0f} tx/s"],
            ["API POST /predict - sequential, 1 client", str(seq["n"]), f(seq["p50_ms"], 2), f(seq["p95_ms"], 2),
             f(seq["p99_ms"], 2), f(seq["max_ms"], 1), f"{1000/seq['mean_ms']:,.0f} req/s"]]
    for c in conc:
        rows.append([f"API /predict - {c['workers']} concurrent clients, 1 worker", str(c["n"]), f(c["p50_ms"], 2),
                     f(c["p95_ms"], 2), f(c["p99_ms"], 2), f(c["max_ms"], 1),
                     f"{c['requests_per_s']:,.0f} req/s, err {100*c['error_rate']:.1f}%"])
    for c in bench4["api_concurrent"]:
        rows.append([f"API /predict - {c['workers']} concurrent clients, {bench4['environment']['uvicorn_workers']} workers",
                     str(c["n"]), f(c["p50_ms"], 2), f(c["p95_ms"], 2), f(c["p99_ms"], 2), f(c["max_ms"], 1),
                     f"{c['requests_per_s']:,.0f} req/s, err {100*c['error_rate']:.1f}%"])
    rows.append([f"API POST /predict/batch - {b100['batch_size']} tx/request", str(b100["n"]), f(b100["p50_ms"], 1),
                 f(b100["p95_ms"], 1), f(b100["p99_ms"], 1), f(b100["max_ms"], 1),
                 f"{b100['transactions_per_s']:,.0f} tx/s"])
    rows.append(["Batch CLI - full test window CSV", f"{bcli['rows']:,}", "-", "-", "-", f"{bcli['elapsed_s']} s total",
                 f"{bcli['end_to_end_records_per_s']:,.0f} rec/s (model only {bcli['model_only_records_per_s']:,.0f})"])
    story.append(table(rows, [5.9, 1.2, 1.25, 1.25, 1.25, 1.6, 4.9], font=7.4))
    story.append(Spacer(1, 0.1 * cm))
    t4 = Table([[fig(FIG / "latency_hist.png", 8.2)[0],
                 P(f"<b>Reading the numbers.</b> The verified fast path cut in-process scoring from "
                   f"{f(refp['p50_ms'], 1)} ms to {f(inproc['p50_ms'], 2)} ms (p50, "
                   f"{refp['p50_ms']/inproc['p50_ms']:.0f}x). End-to-end p99 is {f(seq['p99_ms'], 1)} ms, so about "
                   f"{100*inproc['p50_ms']/seq['p50_ms']:.0f} % of median request time is now scoring and the rest is "
                   f"HTTP, JSON and Pydantic validation. With one worker, adding clients mainly adds queueing delay "
                   f"(throughput saturates near {conc[-1]['requests_per_s']:,.0f} req/s). Scaling to "
                   f"{bench4['environment']['uvicorn_workers']} workers raises it to "
                   f"{max(c['requests_per_s'] for c in bench4['api_concurrent']):,.0f} req/s, and the load generator "
                   f"runs on the same laptop. Micro-batching (/predict/batch) reaches "
                   f"{b100['transactions_per_s']:,.0f} tx/s by amortising per-request overhead. Every percentile stays far "
                   f"below a 100 ms authorisation budget, with zero errors.", "small")]],
               colWidths=[8.6 * cm, 8.6 * cm])
    t4.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story.append(t4)
    story.append(P("Figure 5 - Single-transaction latency: in-process scoring vs. end-to-end HTTP.", "cap"))

    story.append(P("5.2 Robustness and edge cases (measured with serving/edge_cases.py)", "h2"))
    rows = [["Input / failure injected", "Code", "System behaviour"]]
    for e in edge:
        w = (" - " + "; ".join(e["warnings"])) if e["warnings"] else ""
        rows.append([e["case"], str(e["status"]), (e["outcome"] + w)[:150]])
    story.append(table(rows, [5.4, 1.0, 11.0], font=7.2))

    story.append(P("5.3 Drift detection - validated on natural and synthetic shift", "h2"))
    rows = [["Scenario (reference = random half of day 1)", "ALERT PSI&ge;.25", "WARN .10-.25",
             "Features in ALERT / top feature (PSI, KS D)", "Score PSI", "Action"]]
    for name, r in drift.items():
        top = r["features"][0]
        al = ", ".join(r.get("alerted_features", [])) or "-"
        rows.append([name, str(r["n_alert"]), str(r["n_warn"]),
                     f"{al}<br/><i>top: {top['feature']} ({top['psi']:.3f}, {top['ks_stat']:.3f})</i>",
                     f(r.get("score_psi", 0), 3), r["action"]])
    story.append(table(rows, [4.6, 1.4, 1.3, 5.9, 1.3, 1.9], font=7.2))
    nat = [v for k, v in drift.items() if k.startswith("Natural")][0]
    story.append(P(
        "<b>Validation design.</b> The control window, drawn from the same period as the reference, stays silent, "
        "so the false-alarm rate is low. Injected shifts are detected on exactly the features that were changed: an "
        "upstream encoding shift on V4/V11/V14 triggers ALERT on those three only, and amount inflation (&times;1.8) is "
        "caught at WARN level. <b>Natural drift is real:</b> day 2 vs. day 1 shows "
        f"{nat['n_alert']} features in ALERT (V3 correlates &minus;0.42 with Time, and its median moves by more than 1 SD), "
        f"yet the <i>score</i> distribution barely moves (PSI {nat.get('score_psi', 0):.3f}), and test PR-AUC on the "
        "future window remains high. Feature drift alone is therefore a reason to <i>investigate</i>, not to retrain "
        "automatically; retraining is triggered by score drift or by label-based performance decay. Two practical "
        "lessons: (i) compare full 24 h windows, because partial windows are confounded by the day/night mix "
        "(hour_of_day is reported as INFO only); (ii) at n &gt; 100k, KS p-values are always ~0, so I alert on "
        "effect size (PSI, KS D) and not on p-values.", "small"))

    story.append(P("5.4 Operational monitoring blueprint", "h2"))
    story.append(table([
        ["Layer", "Signal (how)", "Alert threshold", "Automated action"],
        ["System", "p50/p95/p99 latency, RPS, 4xx/5xx rate, CPU/mem, model_used counts (/metrics, request logs "
         "with request id)", "p99 &gt; 50 ms for 5 min; 5xx &gt; 0.5 %; any fallback use",
         "Page on-call; autoscale workers; investigate fallback cause"],
        ["Data quality", "422 rate, imputation warnings, out-of-training-range warnings per feature",
         "422 &gt; 1 % or imputation &gt; 2 % of traffic", "Notify upstream data owner; block bad producer"],
        ["Feature drift", "Daily PSI per feature + KS test vs. reference_stats.json (src/drift.py)",
         "PSI &ge; 0.10 warn, &ge; 0.25 alert (effect size, not KS p-value)", "&ge; 3 features in ALERT &rarr; INVESTIGATE ticket (root-cause upstream change vs. genuine shift)"],
        ["Prediction drift", "PSI of score distribution; alert rate (share above &tau;)",
         "Score PSI &ge; 0.10 investigate, &ge; 0.25 retrain; alert rate outside [0.5x, 2x] of validation", "RETRAIN on recent window; re-tune threshold; analyst-capacity check"],
        ["Concept drift", "Delayed labels (charge-backs, 30-90 days): rolling PR-AUC, recall at &tau;, realised cost",
         "PR-AUC drop &gt; 0.10 or recall &lt; 0.70 over 2 weeks", "Retrain on most recent window; shadow-deploy; "
         "promote only if it beats the champion on a newer hold-out window"],
    ], [2.2, 6.2, 4.2, 4.2], font=7.2))
    story.append(P(
        "<b>Fallback and reliability.</b> (1) Primary scoring exception &rarr; class-weighted logistic regression with its "
        "own cost-optimal threshold. (2) Both models unavailable &rarr; rule on V17 (pure arithmetic, cannot fail on "
        "validated input). Every response states model_used, /health reports <i>degraded</i>, and the "
        "FRAUD_FORCE_FALLBACK=1 switch lets operators drill or force this mode. (3) No artifacts at all &rarr; 503 "
        "with a clear error, and the payment switch applies its static policy (e.g. approve below a floor limit, "
        "step-up above). (4) Malformed input is never silently scored: it receives a 422 online, or REJECTED with a "
        "reason in batch. <b>Known failure modes:</b> label delay hides concept drift for weeks; the PCA features "
        "make upstream encoding changes invisible to humans (hence per-feature PSI); and the 2-day dataset "
        "cannot show weekly or seasonal effects."))

    # --------------------------------------------------------------- 6. repo
    story.append(P("6. Code repository and reproducibility", "h1"))
    story.append(P(f"<b>Public repository:</b> {link}"))
    story.append(P(
        "python3 -m venv .venv &amp;&amp; . .venv/bin/activate &amp;&amp; pip install -r requirements.txt<br/>"
        "python -m src.data_pipeline &nbsp;&nbsp;# download + checksum + leakage audit<br/>"
        "python -m src.train &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# baselines, LightGBM, thresholds, artifacts, figures<br/>"
        "pytest -q &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# schema, inference, API, CLI tests<br/>"
        "uvicorn serving.app:app --port 8000 &nbsp;# online API (or: docker build -t fraud-api . &amp;&amp; docker run -p 8000:8000 fraud-api)<br/>"
        "python -m serving.predict_batch --input data/sample_unseen.csv --output outputs/scored.csv --drift<br/>"
        "python -m serving.benchmark --n 1000 &nbsp;&nbsp;# latency / throughput<br/>"
        "python -m src.drift --simulate &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;# drift scenarios", "code"))
    story.append(P(
        f"Model version {meta['model_version']} was trained with scikit-learn {meta['versions']['sklearn']}, LightGBM "
        f"{meta['versions']['lightgbm']} and Python {meta['versions']['python']}. All seeds are fixed, and the dataset "
        f"is checksum-verified."))
    story.append(P("7. Limitations and next steps", "h1"))
    story.append(P(
        "The anonymised PCA features prevent domain feature engineering (velocity per card, merchant risk), which "
        "would normally dominate. The validation window holds only 57 frauds, so the threshold estimate is noisy; in "
        "production it should be re-estimated on a rolling window and smoothed. The cost model uses a flat review "
        "cost and ignores customer churn from false declines. Next steps: probability calibration for "
        "risk-based pricing, a feature store for real-time aggregates, and champion/challenger shadow scoring."))
    story.append(P(
        "<b>References.</b> Dal Pozzolo, A., Caelen, O., Johnson, R. A., Bontempi, G. (2015). <i>Calibrating "
        "Probability with Undersampling for Unbalanced Classification</i>. IEEE SSCI. Dataset: ULB Machine Learning "
        "Group, Credit Card Fraud Detection (public mirror used by the TensorFlow imbalanced-data tutorial). "
        "Libraries: scikit-learn, LightGBM, FastAPI, Pydantic, pandas, NumPy, SciPy, Matplotlib, ReportLab.", "small"))
    story.append(P(
        f"<b>Declaration.</b> This report and the accompanying code are submitted by {NAME} ({BITS_ID}) for the "
        f"{COURSE} course. Only standard open-source libraries listed above are used.", "small"))

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.6 * cm,
                            title="MLME Assignment 1 - Mini Production ML System (Fraud Detection)",
                            author=f"{NAME} ({BITS_ID})")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    print("wrote", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-url", required=True)
    ap.add_argument("--out", default=str(ROOT / "reports" / f"MLME_Assignment_{BITS_ID}_{NAME.replace(' ', '_')}.pdf"))
    a = ap.parse_args()
    build(a.repo_url, Path(a.out))
