"""Robustness probe: fires edge-case payloads at the API and records how each is handled.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

    python -m serving.edge_cases          # -> reports/edge_cases.json
"""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from serving.app import app
from src import config


def base(**kw):
    tx = {"transaction_id": "edge", "Time": 50_000.0, "Amount": 42.5}
    tx.update({f"V{i}": 0.1 for i in range(1, 29)})
    tx.update(kw)
    return tx


def without(*keys):
    tx = base()
    for k in keys:
        tx.pop(k)
    return tx


class _Boom:
    def predict_proba(self, X):
        raise RuntimeError("simulated failure")


def main():
    cases = [
        ("Valid transaction", base()),
        ("3 PCA features null", base(V1=None, V2=None, V3=None)),
        ("15 PCA features omitted", without(*[f"V{i}" for i in range(1, 16)])),
        ("Amount missing", without("Amount")),
        ("Amount negative", base(Amount=-5)),
        ("Amount extreme but plausible (2.5e5)", base(Amount=250_000)),
        ("Amount absurd (1e9)", base(Amount=1e9)),
        ("V14 far outside train range (-80)", base(V14=-80.0)),
        ("V5 corrupted (5000)", base(V5=5000.0)),
        ("Wrong type (Amount='abc')", base(Amount="abc")),
        ("Unknown field ('amount')", {**base(), "amount": 1}),
        ("Time far in future (10 days)", base(Time=864_000.0)),
        ("NaN literal", '{"Time": 1, "Amount": NaN}'),
        ("Non-JSON body", "hello"),
        ("Empty object", {}),
        ("Batch of 1001", {"transactions": [base()] * 1001}),
    ]
    out = []
    with TestClient(app) as c:
        for name, payload in cases:
            path = "/predict/batch" if name.startswith("Batch") else "/predict"
            if isinstance(payload, str):
                r = c.post(path, content=payload, headers={"Content-Type": "application/json"})
            else:
                r = c.post(path, json=payload)
            b = r.json()
            out.append({
                "case": name, "status": r.status_code,
                "outcome": (f"scored by {b['model_used']}, p={b['fraud_probability']:.2e}"
                            if r.status_code == 200 and "model_used" in b else
                            b.get("error", "") if r.status_code != 200 else "ok"),
                "warnings": b.get("warnings", []) if r.status_code == 200 else
                [d["msg"] for d in (b.get("detail") or [])][:1],
            })
        # degradation drills
        s = c.app.state.scorer
        saved = s.primary
        s.primary = _Boom()
        r = c.post("/predict", json=base()).json()
        out.append({"case": "Primary model raises at scoring time", "status": 200,
                    "outcome": f"scored by {r['model_used']}", "warnings": []})
        saved_fb = s.fallback
        s.fallback = _Boom()
        r = c.post("/predict", json=base()).json()
        out.append({"case": "Primary + fallback models both fail", "status": 200,
                    "outcome": f"scored by {r['model_used']}, decision={r['decision']}", "warnings": []})
        s.primary, s.fallback = saved, saved_fb
        c.app.state.scorer = None
        r = c.post("/predict", json=base())
        out.append({"case": "No scorer initialised (artifacts missing)", "status": r.status_code,
                    "outcome": r.json()["error"], "warnings": []})
    (config.REPORT_DIR / "edge_cases.json").write_text(json.dumps(out, indent=2))
    for row in out:
        print(f"{row['status']}  {row['case']:<42} {row['outcome']}  {row['warnings']}")


if __name__ == "__main__":
    main()
