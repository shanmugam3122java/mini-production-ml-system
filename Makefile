# Author: Shanmuga Velan V (BITS ID: 2025EM1200120)
PY ?= .venv/bin/python

.PHONY: setup data train test serve batch drift benchmark report all

setup:            ## create venv + install pinned deps
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

data:             ## download dataset + leakage audit
	$(PY) -m src.data_pipeline

train:            ## train baselines + LightGBM, export artifacts and figures
	$(PY) -m src.train

test:             ## unit + API tests
	$(PY) -m pytest -q

serve:            ## run the REST API on :8000
	$(PY) -m uvicorn serving.app:app --host 0.0.0.0 --port 8000

batch:            ## score the sample unseen file with the batch CLI
	$(PY) -m src.make_sample_input
	$(PY) -m serving.predict_batch --input data/sample_unseen.csv --output outputs/scored_sample.csv --drift --summary-json reports/batch_sample_summary.json

drift:            ## drift-monitoring simulation (PSI/KS)
	$(PY) -m src.drift --simulate

benchmark:        ## latency / throughput profiling
	$(PY) -m serving.benchmark --n 1000

all: data train test batch drift benchmark
