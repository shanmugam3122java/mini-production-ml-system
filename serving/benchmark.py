"""Empirical latency / throughput profiling.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

Usage
-----
    python -m serving.benchmark                       # spawns uvicorn on :8765, runs everything
    python -m serving.benchmark --url http://host:8000 --n 2000

Experiments (each repeated over real, unseen test-window transactions)
-----------------------------------------------------------------------
1. In-process model latency, batch size 1  -> pure scoring cost (no HTTP).
2. API /predict, sequential, 1 client      -> end-to-end request latency p50/p95/p99.
3. API /predict, concurrent clients        -> latency under load + requests/sec.
4. API /predict/batch, 100 tx per request  -> per-request latency and transactions/sec.
5. Batch CLI over the full test window     -> records/sec (vectorised).
Results -> reports/benchmark.json and reports/figures/latency_*.png
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src import config  # noqa: E402
from src.data_pipeline import load_data, temporal_split  # noqa: E402

log = logging.getLogger("benchmark")


def pct(a) -> dict:
    a = np.asarray(a, dtype=float)
    return {"n": int(len(a)), "mean_ms": round(float(a.mean()), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
            "max_ms": round(float(a.max()), 3)}


def wait_ready(url: str, timeout: float = 60) -> None:
    t_end = time.time() + timeout
    while time.time() < t_end:
        try:
            if httpx.get(f"{url}/health", timeout=2).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.3)
    raise RuntimeError("API did not become ready")


def payloads(X, n: int, seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=n, replace=len(X) < n)
    rows = X.iloc[idx].to_dict(orient="records")
    for i, r in enumerate(rows):
        r["transaction_id"] = f"bench-{i}"
    return rows


def bench_inprocess(X, n: int, fast: bool = True) -> dict:
    from serving.model_service import FraudScorer
    os.environ["FRAUD_DISABLE_FAST_PATH"] = "0" if fast else "1"
    s = FraudScorer()
    os.environ.pop("FRAUD_DISABLE_FAST_PATH")
    rows = X.sample(n, random_state=1, replace=len(X) < n)
    for i in range(20):                                   # warm-up
        s.score(rows.iloc[[i]])
    lat = []
    for i in range(n):
        t0 = time.perf_counter()
        s.score(rows.iloc[[i]])
        lat.append((time.perf_counter() - t0) * 1000)
    return pct(lat), lat


def bench_sequential(url: str, rows: list[dict]) -> tuple[dict, list[float]]:
    lat = []
    with httpx.Client(base_url=url, timeout=10) as c:
        for r in rows[:30]:
            c.post("/predict", json=r)                    # warm-up
        for r in rows:
            t0 = time.perf_counter()
            resp = c.post("/predict", json=r)
            lat.append((time.perf_counter() - t0) * 1000)
            assert resp.status_code == 200, resp.text
    return pct(lat), lat


def bench_concurrent(url: str, rows: list[dict], workers: int) -> dict:
    def worker(chunk):
        out = []
        with httpx.Client(base_url=url, timeout=30) as c:
            for r in chunk:
                t0 = time.perf_counter()
                resp = c.post("/predict", json=r)
                out.append(((time.perf_counter() - t0) * 1000, resp.status_code))
        return out

    chunks = [rows[i::workers] for i in range(workers)]
    t0 = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        results = [x for part in ex.map(worker, chunks) for x in part]
    wall = time.perf_counter() - t0
    lat = [r[0] for r in results]
    errors = sum(1 for r in results if r[1] != 200)
    return {**pct(lat), "workers": workers, "requests_per_s": round(len(rows) / wall, 1),
            "error_rate": errors / len(rows)}


def bench_batch_endpoint(url: str, X, n_requests: int, batch: int = 100) -> dict:
    lat = []
    with httpx.Client(base_url=url, timeout=30) as c:
        for k in range(n_requests):
            body = {"transactions": payloads(X, batch, seed=1000 + k)}
            t0 = time.perf_counter()
            resp = c.post("/predict/batch", json=body)
            lat.append((time.perf_counter() - t0) * 1000)
            assert resp.status_code == 200, resp.text
    r = pct(lat)
    r["batch_size"] = batch
    r["transactions_per_s"] = round(batch / (r["mean_ms"] / 1000), 1)
    return r


def bench_batch_cli(X, tmp: Path) -> dict:
    from serving.predict_batch import run
    inp = tmp / "bench_batch_input.csv"
    Xo = X.copy()
    Xo.insert(0, "transaction_id", [f"tx-{i}" for i in range(len(Xo))])
    Xo.to_csv(inp, index=False)
    out = run(inp, tmp / "bench_batch_output.csv", "transaction_id", 50_000, drift=False)
    return {k: out[k] for k in ("rows", "elapsed_s", "end_to_end_records_per_s",
                                "model_only_records_per_s")}


def plot_latency(seq_lat, inproc_lat, path):
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    bins = np.linspace(0, np.percentile(seq_lat, 99.5), 60)
    ax.hist(inproc_lat, bins=bins, alpha=0.7, label="In-process model.score()", color="#4a7fc1")
    ax.hist(seq_lat, bins=bins, alpha=0.7, label="HTTP /predict (end-to-end)", color="#c0392b")
    for q, ls in ((50, "-"), (95, "--"), (99, ":")):
        ax.axvline(np.percentile(seq_lat, q), color="k", ls=ls, lw=1, label=f"API p{q}")
    ax.set_xlabel("Latency (ms)"), ax.set_ylabel("Requests")
    ax.set_title("Single-transaction latency distribution")
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(), fig.savefig(path, dpi=160), plt.close(fig)


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", help="existing API base url; if omitted a local uvicorn is spawned")
    ap.add_argument("--n", type=int, default=1000, help="requests per latency experiment")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--workers", type=int, default=1, help="uvicorn worker processes to spawn")
    ap.add_argument("--quick", action="store_true", help="only the API latency experiments (2-3)")
    ap.add_argument("--out", default=str(config.REPORT_DIR / "benchmark.json"))
    args = ap.parse_args()

    X, _ = temporal_split(load_data()).xy("test")
    rows = payloads(X, args.n)
    proc = None
    url = args.url
    if not url:
        url = f"http://127.0.0.1:{args.port}"
        proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "serving.app:app", "--port", str(args.port),
             "--log-level", "warning", "--workers", str(args.workers)],
            cwd=config.ROOT_DIR, env={**os.environ, "PYTHONPATH": str(config.ROOT_DIR)})
    try:
        wait_ready(url)
        res = {"environment": {"python": platform.python_version(), "platform": platform.platform(),
                               "cpu_count": os.cpu_count(), "uvicorn_workers": args.workers,
                               "n_requests": args.n}}
        if not args.quick:
            log.info("1/5 in-process model latency")
            res["inprocess_single"], inproc_lat = bench_inprocess(X, args.n)
            res["inprocess_single_reference_pipeline"], _ = bench_inprocess(X, min(args.n, 300), fast=False)
        log.info("2/5 sequential API latency")
        res["api_sequential"], seq_lat = bench_sequential(url, rows)
        log.info("3/5 concurrent API latency")
        res["api_concurrent"] = [bench_concurrent(url, payloads(X, args.n, seed=w), w) for w in (4, 16)]
        if not args.quick:
            log.info("4/5 batch endpoint")
            res["api_batch_100"] = bench_batch_endpoint(url, X, n_requests=100)
            log.info("5/5 batch CLI throughput")
            tmp = config.ROOT_DIR / "outputs"
            tmp.mkdir(exist_ok=True)
            res["batch_cli_test_window"] = bench_batch_cli(X, tmp)
            plot_latency(seq_lat, inproc_lat, config.FIGURE_DIR / "latency_hist.png")
        with httpx.Client(base_url=url) as c:
            res["server_metrics_snapshot"] = c.get("/metrics").json()
    finally:
        if proc:
            proc.terminate()
            proc.wait(10)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "server_metrics_snapshot"}, indent=2))


if __name__ == "__main__":
    main()
