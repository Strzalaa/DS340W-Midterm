#!/usr/bin/env python3
# A couple figures for the deck — mostly descriptive (flows vs partisanship, top destinations).

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nyfl.paths import DATA_PROCESSED, OUTPUTS

DYADIC = DATA_PROCESSED / "ny_fl_dyadic_2122.csv"


def main() -> None:
    m = pd.read_csv(DYADIC)
    OUTPUTS.mkdir(parents=True, exist_ok=True)

    if "dest_fips5" not in m.columns or "n_returns" not in m.columns:
        print("Missing columns; skip 06.")
        return

    if "d_dem_two_party_share" in m.columns:
        agg = m.groupby("dest_fips5", as_index=False).agg(
            total_returns=("n_returns", "sum"),
            d_dem=("d_dem_two_party_share", "first"),
        )
    else:
        agg = m.groupby("dest_fips5", as_index=False).agg(total_returns=("n_returns", "sum"))
        agg["d_dem"] = np.nan

    agg = agg.sort_values("total_returns", ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(10, 6))
    plot = agg.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(plot))
    if plot["d_dem"].notna().any():
        norm = plt.Normalize(0, 1)
        bar_colors = plt.cm.RdBu_r(norm(plot["d_dem"].fillna(0.5).values))
    else:
        bar_colors = "steelblue"
    ax.barh(y_pos, plot["total_returns"], color=bar_colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(plot["dest_fips5"].astype(str))
    ax.set_xlabel("Total IRS returns (NY→FL into county)")
    ax.set_ylabel("Destination FL county FIPS")
    ax.set_title("Top FL destination counties by NY→FL flow volume (IRS 2021–2022)")
    fig.tight_layout()
    fig.savefig(OUTPUTS / "top_fl_destinations_by_flow.png", dpi=150)
    plt.close()
    print(f"Saved {OUTPUTS / 'top_fl_destinations_by_flow.png'}")

    if "d_dem_two_party_share" in m.columns:
        m["log_flow"] = np.log1p(m["n_returns"])
        fig, ax = plt.subplots(figsize=(7, 5))
        sub = m.dropna(subset=["d_dem_two_party_share"])
        ax.scatter(sub["d_dem_two_party_share"], sub["log_flow"], alpha=0.35, s=12, c="darkblue")
        ax.set_xlabel("Destination county Dem two-party share")
        ax.set_ylabel("log(1 + returns)")
        ax.set_title("Ecological sorting: NY→FL dyads vs FL destination partisanship")
        fig.tight_layout()
        fig.savefig(OUTPUTS / "gimpel_style_flow_vs_dest_dem.png", dpi=150)
        plt.close()
        print(f"Saved {OUTPUTS / 'gimpel_style_flow_vs_dest_dem.png'}")


if __name__ == "__main__":
    main()
