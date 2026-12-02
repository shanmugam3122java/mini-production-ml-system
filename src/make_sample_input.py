"""Create `data/sample_unseen.csv`: unlabeled rows from the held-out test window
plus a few deliberately malformed rows, used to demo the batch CLI.

Author : Shanmuga Velan V (BITS ID: 2025EM1200120)

    python -m src.make_sample_input
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.data_pipeline import load_data, temporal_split


def main(n: int = 500) -> None:
    s = temporal_split(load_data())
    te = s.test
    # keep every fraud in a small sample so the demo shows some REVIEW decisions
    frauds = te[te[config.TARGET] == 1].head(10)
    legit = te[te[config.TARGET] == 0].sample(n - len(frauds), random_state=7)
    sample = pd.concat([frauds, legit]).sample(frac=1, random_state=7)
    sample = sample[config.RAW_FEATURES].reset_index(drop=True).astype(object)
    sample.insert(0, "transaction_id", [f"TX{100000 + i}" for i in range(len(sample))])

    # edge cases
    sample.loc[0, "V3"] = np.nan                      # missing feature -> imputed + warning
    sample.loc[1, "Amount"] = -20                     # invalid -> REJECTED
    sample.loc[2, "V7"] = "corrupt"                   # non-numeric -> REJECTED
    sample.loc[3, "Amount"] = 250_000                 # extreme but valid -> scored + warning
    sample.loc[4, "V10"] = 5000                       # corrupted PCA -> REJECTED
    out = config.DATA_DIR / "sample_unseen.csv"
    sample.to_csv(out, index=False)
    print(f"wrote {len(sample)} rows -> {out}")


if __name__ == "__main__":
    main()
