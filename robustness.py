"""Matched sensitivity runs. Invoke with python robustness.py new_directory."""

import sys
from pathlib import Path

import pandas as pd
from better_arima.experiment import run

settings = {
    "reference": {},
    "rate_0": {"rate": 0.0},
    "rate_025": {"rate": 0.025},
    "quadrature_19": {"order": 19},
    "tilt_0": {"tilt": 0.0},
    "block_20": {"block": 20},
    "shared": {"grid_type": "shared"},
    "december": {"december": True},
}
if __name__ == "__main__":
    base = Path(sys.argv[1])
    rows = []
    for key, kw in settings.items():
        dst = base / key
        if not (dst / "summary.json").is_file():
            run(dst, device="cpu", **kw)
        r = pd.read_csv(dst / "comparisons.csv")
        r.insert(0, "variant", key)
        rows.append(r)
    pd.concat(rows, ignore_index=True).to_csv(base / "robustness.csv", index=False)
