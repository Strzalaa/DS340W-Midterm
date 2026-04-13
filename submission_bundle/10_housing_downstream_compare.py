#!/usr/bin/env python3
# For each Layer 3 backend: run 04 → 03, then fit Layer 2 GLM Poisson (full spec) and record deviance.
# Requires existing flows + covariates (run 01, 02 before this, or full run_all).
# Writes outputs/tables/housing_downstream_glm_comparison.csv and merges with
# housing_ml_backend_comparison.csv when present → housing_novelty_full_comparison.csv

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.families import Poisson

from nyfl.paths import DATA_PROCESSED, OUTPUTS

DYADIC = DATA_PROCESSED / "ny_fl_dyadic_2122.csv"
COMPARE_ML = OUTPUTS.parent / "tables" / "housing_ml_backend_comparison.csv"
OUT_DOWN = OUTPUTS.parent / "tables" / "housing_downstream_glm_comparison.csv"
OUT_FULL = OUTPUTS.parent / "tables" / "housing_novelty_full_comparison.csv"

DEFAULT_BACKENDS = ("lgbm", "sklearn_gbr", "hist_gbrt")


def _prep(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    if "distance_km" in m.columns:
        m["log_distance_km"] = np.log1p(m["distance_km"].clip(lower=0))
    for c in ["o_population", "d_population"]:
        if c in m.columns:
            m[f"log_{c}"] = np.log1p(m[c].clip(lower=0))
    return m


def layer2_cols(m: pd.DataFrame) -> list[str]:
    """Same covariate family as scripts/09_glm_block_knockout.py (full block)."""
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


def glm_poisson_metrics(m: pd.DataFrame, cols: list[str]) -> dict[str, float | int | str]:
    y = m["n_returns"].astype(float)
    X = m[cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    ok = y.notna() & X.notna().all(axis=1)
    if "origin_fips5" in m.columns:
        ok = ok & m["origin_fips5"].notna()
    y = y.loc[ok]
    X = X.loc[ok]
    if len(y) < 5 or X.shape[1] < 1:
        return {"error": "insufficient rows or no predictors"}
    Xc = sm.add_constant(X, has_constant="add")
    try:
        glm = sm.GLM(y, Xc, family=Poisson())
        res = glm.fit()
        return {
            "null_deviance": float(res.null_deviance),
            "deviance": float(res.deviance),
            "aic": float(res.aic),
            "nobs": int(res.nobs),
            "error": "",
        }
    except Exception as e:
        return {"error": str(e)[:500]}


def run_pipeline(backend: str) -> tuple[bool, str]:
    """Run 04 then 03 for one backend."""
    py = sys.executable
    r04 = subprocess.run(
        [py, str(ROOT / "scripts" / "04_housing_gbdt_county.py"), "--backend", backend],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if r04.returncode != 0:
        return False, (r04.stderr or r04.stdout or "04 failed")[-2000:]
    r03 = subprocess.run(
        [py, str(ROOT / "scripts" / "03_merge_and_dyadic.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
    )
    if r03.returncode != 0:
        return False, (r03.stderr or r03.stdout or "03 failed")[-2000:]
    return True, ""


def main() -> None:
    p = argparse.ArgumentParser(
        description="Layer 2 GLM Poisson fit (full spec) after each Layer 3 backend; writes comparison CSVs."
    )
    p.add_argument(
        "--backends",
        nargs="*",
        default=list(DEFAULT_BACKENDS),
        help=f"Backends to try (default: {DEFAULT_BACKENDS})",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Only fit GLM on current ny_fl_dyadic_2122.csv (no 04/03 re-run). Uses backend column 'current_file'.",
    )
    args = p.parse_args()

    OUTPUTS.parent.mkdir(parents=True, exist_ok=True)
    (OUTPUTS.parent / "tables").mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []

    if args.dry_run:
        if not DYADIC.is_file():
            print(f"Missing {DYADIC}; run pipeline first.")
            sys.exit(1)
        m = _prep(pd.read_csv(DYADIC, dtype={"origin_fips5": str, "dest_fips5": str}))
        cols = layer2_cols(m)
        met = glm_poisson_metrics(m, cols)
        met["backend"] = "current_file"
        met["pipeline_ok"] = True
        rows.append(met)
    else:
        for backend in args.backends:
            ok, err = run_pipeline(backend)
            rec: dict = {"backend": backend, "pipeline_ok": ok}
            if not ok:
                rec["error"] = err
                rows.append(rec)
                print(f"[{backend}] pipeline FAILED\n{err[:500]}")
                continue
            if not DYADIC.is_file():
                rec["error"] = "dyadic file missing after 03"
                rows.append(rec)
                continue
            m = _prep(pd.read_csv(DYADIC, dtype={"origin_fips5": str, "dest_fips5": str}))
            cols = layer2_cols(m)
            if len(cols) < 2:
                rec["error"] = "fewer than 2 Layer-2 columns"
                rows.append(rec)
                continue
            met = glm_poisson_metrics(m, cols)
            met["backend"] = backend
            met["pipeline_ok"] = True
            rows.append(met)
            print(f"[{backend}] null_dev={met.get('null_deviance')} deviance={met.get('deviance')} n={met.get('nobs')}")

    out = pd.DataFrame(rows)
    out.to_csv(OUT_DOWN, index=False)
    print(f"\nWrote {OUT_DOWN}")

    if COMPARE_ML.is_file() and not out.empty:
        ml = pd.read_csv(COMPARE_ML)
        # One row per backend from ML compare (may have multiple targets); aggregate by backend for merge
        if "target" in ml.columns:
            ml_home = ml[ml["target"] == "median_home_value"].drop_duplicates(subset=["backend"])
        else:
            ml_home = ml
        if not ml_home.empty:
            agg = ml_home.groupby("backend", as_index=False).agg(
                {"mae": "first", "rmse": "first", "split": "first", "error": "first"}
            )
            merged = out.merge(agg, on="backend", how="outer", suffixes=("", "_ml"))
        else:
            merged = out
        merged.to_csv(OUT_FULL, index=False)
        print(f"Wrote {OUT_FULL} (merged with {COMPARE_ML.name})")
    else:
        out.to_csv(OUT_FULL, index=False)
        print(f"Wrote {OUT_FULL} (no ML compare file at {COMPARE_ML})")


if __name__ == "__main__":
    main()
