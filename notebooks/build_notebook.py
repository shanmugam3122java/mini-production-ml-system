"""Generates notebooks/walkthrough.ipynb (executed afterwards with nbconvert).

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)
"""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("# MLME Assignment 1 - Mini Production ML System: Card-Fraud Detection\n"
       "\n"
       "**Name:** Shanmuga Velan V\n"
       "\n"
       "**BITS ID:** 2025EM1200120\n"
       "\n"
       "**Course:** Machine Learning Model Engineering (BITS Pilani WILP)\n"
       "\n"
       "This notebook is a *read-only walkthrough*. All production logic lives in `src/` and "
       "`serving/`; the notebook only imports and visualises it, so nothing here is needed to "
       "train or serve the model."),
    code("import os, sys, json\n"
         "from pathlib import Path\n"
         "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
         "os.chdir(ROOT); sys.path.insert(0, str(ROOT))\n"
         "import numpy as np, pandas as pd, matplotlib.pyplot as plt\n"
         "from src import config\n"
         "from src.data_pipeline import load_data, temporal_split, leakage_audit\n"
         "pd.set_option('display.width', 140)"),
    md("## 1. Data and class imbalance"),
    code("df = load_data()\n"
         "print(df.shape)\n"
         "df[config.TARGET].value_counts().rename({0: 'legit', 1: 'fraud'}).to_frame('count')"
         ".assign(pct=lambda d: (100 * d['count'] / d['count'].sum()).round(3))"),
    code("fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))\n"
         "hours = (df.Time // 3600).astype(int)\n"
         "df.groupby(hours)[config.TARGET].mean().mul(100).plot(ax=ax[0], color='#c0392b')\n"
         "ax[0].set(title='Fraud rate (%) by hour since start', xlabel='hour', ylabel='%')\n"
         "for c, col in ((0, '#4a7fc1'), (1, '#c0392b')):\n"
         "    ax[1].hist(np.log1p(df.loc[df.Class == c, 'Amount']), bins=50, alpha=.6, density=True,"
         " color=col, label=['legit', 'fraud'][c])\n"
         "ax[1].set(title='log(1+Amount) by class', xlabel='log1p(Amount)'); ax[1].legend()\n"
         "plt.tight_layout()"),
    md("## 2. Leak-free temporal split and audit"),
    code("splits = temporal_split(df)\n"
         "audit = leakage_audit(splits)\n"
         "pd.DataFrame({k: audit[k] for k in ('rows', 'fraud_count', 'fraud_rate')})"),
    code("audit['checks']"),
    md("## 3. Offline results (produced by `python -m src.train`)"),
    code("m = json.loads((config.REPORT_DIR / 'metrics.json').read_text())\n"
         "rows = {name: r['test'] for name, r in m['models'].items()}\n"
         "cols = ['pr_auc', 'roc_auc', 'recall_at_p80', 'precision', 'recall', 'f1', 'f1_macro',"
         " 'alerts', 'total_cost', 'savings_vs_no_model_pct']\n"
         "pd.DataFrame(rows).T[cols].astype(float).round(3)"),
    code("pd.DataFrame(m['details']['lightgbm']['search']).sort_values('val_pr_auc', ascending=False)"),
    code("m['split_ablation']"),
    md("## 4. Scoring unseen records through the serving layer"),
    code("from fastapi.testclient import TestClient\n"
         "from serving.app import app\n"
         "X_test, y_test = splits.xy('test')\n"
         "fraud_row = X_test[y_test == 1].iloc[0].to_dict()\n"
         "with TestClient(app) as c:\n"
         "    print(c.get('/health').json())\n"
         "    print(c.post('/predict', json={'transaction_id': 'demo-fraud', **fraud_row}).json())\n"
         "    bad = c.post('/predict', json={'Time': 10, 'Amount': -5})\n"
         "    print(bad.status_code, bad.json()['error'])"),
    md("## 5. Drift monitoring demo"),
    code("from src.drift import drift_report\n"
         "import joblib\n"
         "ref = json.loads(config.REFERENCE_STATS_PATH.read_text())\n"
         "shifted = X_test.copy(); shifted['Amount'] *= 1.8\n"
         "rep = drift_report(shifted, ref)\n"
         "pd.DataFrame(rep['features']).head(6)"),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("walkthrough.ipynb")
nbf.write(nb, out)
print("wrote", out)
