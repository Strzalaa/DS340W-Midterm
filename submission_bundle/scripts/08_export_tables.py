#!/usr/bin/env python3
# Tiny summary CSVs (N, total returns, top FL destinations) for dropping into the paper/slides.

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from nyfl.paths import DATA_PROCESSED, OUTPUTS

OUT_DIR = OUTPUTS.parent / "tables"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    flows = pd.read_csv(DATA_PROCESSED / "ny_fl_flows_2122.csv")
    dyad = pd.read_csv(DATA_PROCESSED / "ny_fl_dyadic_2122.csv")

    summary = pd.DataFrame(
        [
            {
                "metric": "NY→FL county-pair flows (rows)",
                "value": len(flows),
            },
            {
                "metric": "Total returns (sum)",
                "value": flows["n_returns"].sum(),
            },
            {
                "metric": "Mean returns per pair",
                "value": flows["n_returns"].mean(),
            },
            {
                "metric": "Dyadic rows",
                "value": len(dyad),
            },
        ]
    )
    summary.to_csv(OUT_DIR / "summary_metrics.csv", index=False)

    top = (
        flows.groupby("dest_fips5", as_index=False)["n_returns"]
        .sum()
        .sort_values("n_returns", ascending=False)
        .head(15)
    )
    top.to_csv(OUT_DIR / "top15_fl_destinations.csv", index=False)

    print(f"Wrote {OUT_DIR / 'summary_metrics.csv'} and top15_fl_destinations.csv")


if __name__ == "__main__":
    main()
