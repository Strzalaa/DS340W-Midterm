#!/usr/bin/env python3
# Huang-style block knockouts on Layer 2 GLM Poisson (parallel to script 07 OLS ablations).

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.families import Poisson

from nyfl.paths import DATA_PROCESSED

DYADIC = DATA_PROCESSED / "ny_fl_dyadic_2122.csv"
OUT = DATA_PROCESSED / "ablation_glm_poisson_results.txt"


def _prep(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    if "distance_km" in m.columns:
        m["log_distance_km"] = np.log1p(m["distance_km"].clip(lower=0))
    for c in ["o_population", "d_population"]:
        if c in m.columns:
            m[f"log_{c}"] = np.log1p(m[c].clip(lower=0))
    return m


def layer2_cols(m: pd.DataFrame) -> list[str]:
    base_cols = [
        "abs_diff_dem_two_party_share",
        "abs_diff_log_pop_density",
        "abs_diff_pct_nh_white",
        "dest_more_dem",
        "log_distance_km",
        "log_o_population",
        "log_d_population",
    ]
    if "dest_lower_rent_than_origin" in m.columns:
        base_cols.append("dest_lower_rent_than_origin")
    if "dest_lower_rent_pressure_than_origin" in m.columns:
        base_cols.append("dest_lower_rent_pressure_than_origin")
    if "dyadic_housing_gap" in m.columns:
        base_cols.append("dyadic_housing_gap")
    if "dyadic_affordability_gap" in m.columns:
        base_cols.append("dyadic_affordability_gap")
    if "abs_diff_affordability_index" in m.columns:
        base_cols.append("abs_diff_affordability_index")
    return [c for c in base_cols if c in m.columns]


BLOCKS: dict[str, list[str] | None] = {
    "full": None,
    "no_political": [
        "abs_diff_dem_two_party_share",
        "dest_more_dem",
    ],
    "no_housing": [
        "dyadic_housing_gap",
        "dyadic_affordability_gap",
        "abs_diff_affordability_index",
        "dest_lower_rent_than_origin",
        "dest_lower_rent_pressure_than_origin",
    ],
    "no_distance": ["log_distance_km"],
}


def fit_glm_poisson(m: pd.DataFrame, cols: list[str]) -> str:
    y = m["n_returns"].astype(float)
    X = m[cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    ok = y.notna() & X.notna().all(axis=1)
    if "origin_fips5" in m.columns:
        ok = ok & m["origin_fips5"].notna()
    y = y.loc[ok]
    X = X.loc[ok]
    if len(y) < 5 or X.shape[1] < 1:
        return "SKIPPED — insufficient rows.\n"
    Xc = sm.add_constant(X, has_constant="add")
    try:
        glm = sm.GLM(y, Xc, family=Poisson())
        res = glm.fit()
        return (
            res.summary().as_text()
            + f"\nNull deviance: {res.null_deviance:.4f}  Deviance: {res.deviance:.4f}  N: {int(res.nobs)}\n"
        )
    except Exception as e:
        return f"ERROR: {e}\n"


def main() -> None:
    m = _prep(pd.read_csv(DYADIC, dtype={"origin_fips5": str, "dest_fips5": str}))
    full_cols = layer2_cols(m)
    if len(full_cols) < 2:
        msg = "Layer 2 GLM knockouts: SKIPPED — need at least two covariates.\n"
        OUT.write_text(msg)
        print(msg)
        return

    lines: list[str] = []
    lines.append("GLM Poisson block knockouts (Layer 2 — same covariate family as scripts/05)\n\n")

    for label, drop in BLOCKS.items():
        use_cols = [c for c in full_cols if not drop or c not in drop]
        if len(use_cols) < 1:
            lines.append(f"=== {label} === SKIPPED (no columns left)\n\n")
            continue
        lines.append(f"=== {label} ===  (predictors: {', '.join(use_cols)})\n")
        lines.append(fit_glm_poisson(m, use_cols))
        lines.append("\n")

    text = "".join(lines)
    OUT.write_text(text)
    print(text)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
