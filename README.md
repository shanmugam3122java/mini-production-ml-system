# Mini Production ML System — Real-time Card-Fraud Detection

**Name:** Shanmuga Velan V
**BITS ID:** 2025EM1200120
**Course:** Machine Learning Model Engineering — Graded Assignment 1 (BITS Pilani WILP)
**Use case:** Option B — Financial Transaction Fraud Detection (classification, extreme imbalance, low-latency REST API)

This project covers the full ML lifecycle for a fraud-scoring system: leak-free temporal splitting, baselines vs. LightGBM, cost-optimal thresholding, serialised artifacts, a FastAPI service with Pydantic contracts and a 3-level fallback chain, a batch CLI, latency/throughput benchmarks, an edge-case probe and PSI/KS drift monitoring.
The full write-up is the PDF report in [`reports/`](reports/).

---

## Results at a glance (held-out *future* test window, 56,962 tx, 75 frauds)

| Model | PR-AUC | Precision | Recall | F1 | Fraud cost avoided |
|---|---|---|---|---|---|
| Dummy prior | 0.001 | – | 0.00 | 0.00 | 0 % |
| Rule: `-V17 ≥ 2.28` | 0.475 | 0.59 | 0.51 | 0.55 | 43.6 % |
| Logistic Regression (balanced) | 0.740 | 0.75 | 0.72 | 0.74 | 58.1 % |
| **LightGBM (served)** | **0.790** [0.68, 0.86] | **0.70** | **0.75** | **0.72** | **61.6 %** |

| Serving metric (laptop, 1 uvicorn worker) | p50 | p95 | p99 |
|---|---|---|---|
| In-process scoring (verified fast path) | 0.84 ms | 1.10 ms | 1.40 ms |
| `POST /predict` end-to-end over HTTP | 5.1 ms | 6.5 ms | 7.1 ms |
| Batch CLI throughput | 15,845 records/s end-to-end | | |

The numbers are produced by the scripts below and stored in [`reports/metrics.json`](reports/metrics.json) and [`reports/benchmark.json`](reports/benchmark.json).

---

## Quick start

Tested with **Python 3.13** on Linux. All dependencies are pinned in `requirements.txt`; the full transitive freeze is in `requirements-lock.txt`.

```bash
git clone https://github.com/shanmugam3122java/mini-production-ml-system.git && cd mini-production-ml-system
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # or: pip install -r requirements-lock.txt

python -m src.data_pipeline                # downloads data (150 MB, SHA-256 verified) + leakage audit
python -m src.train                        # baselines + LightGBM + thresholds -> artifacts/, reports/  (~8 min on a laptop)
pytest -q                                  # 37 tests: schemas, inference integrity, API, batch CLI
```

The trained artifacts are already committed in `artifacts/`, so **serving works without retraining** (only `src/` and `serving/` are needed).
`make all` runs the whole pipeline. See the `Makefile` for the individual targets.

### Online API

```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
# interactive docs: http://localhost:8000/docs
```

```bash
curl -s localhost:8000/health
# {"status":"ok","primary_loaded":true,"fallback_loaded":true,"model_version":"20261202113958","uptime_s":3.1}

curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "transaction_id": "TX-0001", "Time": 151200, "Amount": 149.62,
  "V1": 0.1, "V2": 0.1, "V3": 0.1, "V4": 5.1, "V5": 0.1, "V6": 0.1, "V7": 0.1, "V8": 0.1, "V9": 0.1,
  "V10": -5.2, "V11": 0.1, "V12": -7.3, "V13": 0.1, "V14": -8.5, "V15": 0.1, "V16": 0.1, "V17": -9.1,
  "V18": 0.1, "V19": 0.1, "V20": 0.1, "V21": 0.1, "V22": 0.1, "V23": 0.1, "V24": 0.1, "V25": 0.1,
  "V26": 0.1, "V27": 0.1, "V28": 0.1 }'
# {"transaction_id":"TX-0001","fraud_probability":0.984514,"is_fraud":true,"decision":"REVIEW",
#  "threshold":0.603882,"model_used":"primary_lightgbm","warnings":[],"model_version":"20261202113958","latency_ms":0.946}

curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{"Time": 1, "Amount": -5}'
# HTTP 422 {"error":"invalid_payload","detail":[{"loc":["body","Amount"],"msg":"Input should be greater than or equal to 0",...}],"request_id":"..."}
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness/readiness: `ok` / `degraded` (fallback in use) / `unavailable` (503) |
| `GET /metadata` | model version, thresholds, training metrics, library versions |
| `GET /metrics` | rolling p50/p95/p99 latency, status-code counts, fallback usage, alert count |
| `POST /predict` | score one transaction |
| `POST /predict/batch` | score 1–1000 transactions in one call |

Docker is optional: `docker build -t fraud-api . && docker run -p 8000:8000 fraud-api`.

### Batch scoring

```bash
python -m src.make_sample_input            # 500 unseen test-window rows incl. 5 planted defects
python -m serving.predict_batch --input data/sample_unseen.csv --output outputs/scored.csv \
       --id-col transaction_id --drift --summary-json reports/batch_sample_summary.json
```

The CLI streams input in chunks and validates every row with vectorised checks. Invalid rows are written as `REJECTED` with a reason, never dropped silently. It also echoes record ids, logs throughput, and can run drift checks on the batch.

### Profiling, robustness and drift

```bash
python -m serving.benchmark --n 1000                       # latency percentiles + throughput -> reports/benchmark.json
python -m serving.benchmark --n 1000 --workers 4 --quick --port 8766 --out reports/benchmark_4workers.json
python -m serving.edge_cases                               # malformed/extreme inputs + failure drills -> reports/edge_cases.json
python -m src.drift --simulate                             # PSI/KS on control, natural & injected drift
python -m src.drift --input some_new_batch.csv             # check any new batch against the training reference
```

### Rebuild the report

```bash
python docs/make_diagrams.py
python docs/build_report.py --repo-url https://github.com/<user>/mini-production-ml-system
```

---

## Repository layout

```
mini-production-ml-system/
├── README.md
├── requirements.txt          # pinned direct dependencies
├── requirements-lock.txt     # full pip freeze
├── Makefile  Dockerfile  .dockerignore  .gitignore
├── data/                     # creditcard.csv is downloaded here (git-ignored); sample_unseen.csv for the batch demo
├── artifacts/
│   ├── fraud_model.joblib        # sklearn Pipeline: feature engineering + imputer + LightGBM
│   ├── fallback_logreg.joblib    # sklearn Pipeline: features + imputer + clipper + scaler + LogReg
│   ├── model_metadata.json       # version, data hash, split cut-offs, thresholds, rule fallback, feature ranges
│   └── reference_stats.json      # PSI bins + KS quantiles for drift monitoring
├── src/
│   ├── config.py             # single source of truth: paths, schema, split ratios, cost model, drift thresholds
│   ├── data_pipeline.py      # download + checksum, schema validation, temporal split, leakage audit
│   ├── features.py           # TransactionFeatures (hour sin/cos, log amount), preprocessors
│   ├── train.py              # baselines, LightGBM imbalance grid, threshold tuning, split ablation, export
│   ├── evaluate.py           # PR-AUC, F1, recall@precision, business cost, bootstrap CI, plots
│   ├── drift.py              # PSI / KS drift reports + simulation
│   └── make_sample_input.py
├── serving/
│   ├── app.py                # FastAPI service (lifespan model loading, middleware, error contract)
│   ├── schemas.py            # Pydantic request/response contracts
│   ├── model_service.py      # FraudScorer: verified fast path + fallback chain (shared by API and CLI)
│   ├── predict_batch.py      # batch CLI
│   ├── benchmark.py          # latency/throughput profiling
│   └── edge_cases.py         # robustness probe
├── tests/                    # pytest: schemas, inference integrity, fast-path parity, API, CLI, drift, split
├── reports/                  # metrics.json, benchmark*.json, drift_report.json, edge_cases.json, figures/, PDF report
├── docs/                     # architecture diagrams + report builder
└── notebooks/walkthrough.ipynb   # read-only walkthrough (EDA, audit, results, API demo)
```

## Key design decisions

- **Temporal split, not random.** Train covers 0–33.4 h, validation 33.4–40.4 h and test 40.4–48 h. A random split over-states test PR-AUC (0.818 vs 0.790).
- **Leakage controls.** All preprocessing is fitted inside sklearn Pipelines on train only. Raw `Time` is never a feature; only the cyclic hour-of-day is. Model selection and thresholds use validation only, and the test window is scored once. `reports/leakage_audit.json` records all checks, including cross-split duplicate vectors (none of them fraudulent).
- **Imbalance.** Moderate re-weighting (`scale_pos_weight ≈ √ratio = 22`) beat both no weighting and full inverse-frequency weighting, which over-fits badly. The operating point is then set by **cost-optimal threshold moving**: review cost of 5 vs. loss of max(amount, 10) per missed fraud. No synthetic oversampling is used.
- **Training/serving parity.** The served artifact *is* the training pipeline. The low-latency NumPy path reuses its fitted parameters and must pass a parity self-check at start-up; a unit test also asserts parity.
- **Graceful degradation.** LightGBM falls back to logistic regression (with its own threshold), then to the V17 rule, and finally to a 503 response. `model_used` appears in every response, `/health` reports `degraded`, and `FRAUD_FORCE_FALLBACK=1` lets you run drills.
- **Monitoring.** PSI and KS are computed per feature against `reference_stats.json`, plus score-distribution PSI. The monitor alerts on effect size, not KS p-values, and compares full 24 h windows.

## Dataset

ULB Machine Learning Group, *Credit Card Fraud Detection* (European cardholders, Sept 2013; 284,807 transactions, 492 frauds). Dal Pozzolo et al., *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE SSCI 2015.
Fetched from the public mirror used by the TensorFlow imbalanced-data tutorial; SHA-256 is verified in `src/data_pipeline.py`.

## Author

Shanmuga Velan V — BITS ID 2025EM1200120 — submitted for *Machine Learning Model Engineering*, BITS Pilani WILP.
