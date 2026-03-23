#!/usr/bin/env python3
# Regressions for the paper: log-OLS with interaction + optional FE, then count models (Poisson/NB/GEE).
# Housing gap only shows up if you ran 04 before 03 (see run_all.sh order).

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.cov_struct import Independence
from statsmodels.genmod.families import NegativeBinomial, Poisson
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.regression.linear_model import OLS

from nyfl.paths import DATA_PROCESSED, OUTPUTS

DYADIC = DATA_PROCESSED / "ny_fl_dyadic_2122.csv"
OUT_LAYER1 = DATA_PROCESSED / "regression_layer1_ols_summary.txt"
OUT_LAYER1_FE = DATA_PROCESSED / "regression_layer1_twoway_fe_summary.txt"
OUT_LAYER2 = DATA_PROCESSED / "regression_layer2_count_glm_summary.txt"


def _prep(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m["log_flow"] = np.log1p(m["n_returns"])
    if {"o_dem_two_party_share", "d_dem_two_party_share"}.issubset(m.columns):
        m["dem_origin_x_dest"] = m["o_dem_two_party_share"] * m["d_dem_two_party_share"]
    if "distance_km" in m.columns:
        m["log_distance_km"] = np.log1p(m["distance_km"].clip(lower=0))
    for c in ["o_population", "d_population"]:
        if c in m.columns:
            m[f"log_{c}"] = np.log1p(m[c].clip(lower=0))
    return m


def fit_layer1_interaction(m: pd.DataFrame) -> str:
    # Main spec: log flows ~ politics (incl. interaction) + logs + housing gap, cluster by origin.
    cols = [
        "o_dem_two_party_share",
        "d_dem_two_party_share",
        "dem_origin_x_dest",
        "log_distance_km",
        "log_o_population",
        "log_d_population",
    ]
    if "dyadic_housing_gap" in m.columns:
        cols.append("dyadic_housing_gap")
    if "dyadic_affordability_gap" in m.columns:
        cols.append("dyadic_affordability_gap")
    cols = [c for c in cols if c in m.columns]
    y = m["log_flow"]
    X = m[cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    ok = y.notna() & X.notna().all(axis=1)
    if "origin_fips5" in m.columns:
        ok = ok & m["origin_fips5"].notna()
    y = y.loc[ok]
    X = X.loc[ok]
    groups = m.loc[ok, "origin_fips5"].astype(str) if "origin_fips5" in m.columns else None

    if len(y) < 10 or X.shape[1] < 2:
        return "Layer 1 (interaction OLS): SKIPPED — insufficient complete rows.\n"

    X = sm.add_constant(X, has_constant="add")
    model = OLS(y, X)
    try:
        if groups is not None and groups.nunique() > 1:
            res = model.fit(cov_type="cluster", cov_kwds={"groups": groups})
            header = "Layer 1 — log(1+returns) OLS, clustered SE by origin\n"
        else:
            res = model.fit(cov_type="HC1")
            header = "Layer 1 — log(1+returns) OLS, HC1 (not enough clusters for clustering)\n"
    except Exception as e:
        res = model.fit(cov_type="HC1")
        header = f"Layer 1 — log(1+returns) OLS, HC1 (clustering blew up: {e})\n"

    return header + res.summary().as_text() + "\n"


def fit_layer1_twoway_fe(m: pd.DataFrame) -> str:
    # Two-way county FE — needs a lot of rows; if N is tiny you'll get garbage SEs. That's a data problem, not you.
    try:
        import patsy
    except ImportError:
        return "Layer 1 (two-way FE): SKIPPED — install patsy for FE formulas.\n"

    need = {"origin_fips5", "dest_fips5", "log_flow", "log_distance_km"}
    if not need.issubset(m.columns):
        return "Layer 1 (two-way FE): SKIPPED — missing FIPS or log_distance_km.\n"

    parts = ["log_flow ~ 1 + log_distance_km"]
    for c in [
        "abs_diff_dem_two_party_share",
        "dest_more_dem",
        "dyadic_housing_gap",
        "dyadic_affordability_gap",
    ]:
        if c in m.columns:
            parts[0] += f" + {c}"
    formula = parts[0] + " + C(origin_fips5) + C(dest_fips5)"
    try:
        y, X = patsy.dmatrices(formula, data=m, return_type="dataframe")
    except Exception as e:
        return f"Layer 1 (two-way FE): formula error: {e}\n"

    y = y.iloc[:, 0]
    ok = y.notna() & X.notna().all(axis=1)
    y, X = y.loc[ok], X.loc[ok]
    if len(y) < 10:
        return "Layer 1 (two-way FE): SKIPPED — insufficient rows after FE design.\n"

    # pandas gets weird if you index with a bool series that shares a name with a column; use y.index instead
    if "origin_fips5" in m.columns:
        origin = m.loc[y.index, "origin_fips5"].astype(str)
    else:
        origin = None
    model = OLS(y, X)
    try:
        if origin is not None and origin.nunique() > 1:
            res = model.fit(cov_type="cluster", cov_kwds={"groups": origin})
            head = "Layer 1 — two-way county FE, SE clustered by origin\n"
        else:
            res = model.fit(cov_type="HC1")
            head = "Layer 1 — two-way county FE, HC1\n"
    except Exception:
        res = model.fit(cov_type="HC1")
        head = "Layer 1 — two-way county FE, HC1 (cluster fallback)\n"
    # FE output is enormous; trim so the txt file stays usable
    txt = res.summary().as_text()
    if len(txt) > 12000:
        txt = txt[:12000] + "\n... [truncated; full FE table very long] ...\n"
    return head + txt + "\n"


def fit_layer2_glm(m: pd.DataFrame) -> str:
    # Count models on raw returns — a few variants so you can pick what behaves.
    lines: list[str] = []
    y_count = m["n_returns"].astype(float)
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
    if "dyadic_housing_gap" in m.columns:
        base_cols.append("dyadic_housing_gap")
    if "dyadic_affordability_gap" in m.columns:
        base_cols.append("dyadic_affordability_gap")
    if "abs_diff_affordability_index" in m.columns:
        base_cols.append("abs_diff_affordability_index")
    if "dest_lower_rent_pressure_than_origin" in m.columns:
        base_cols.append("dest_lower_rent_pressure_than_origin")

    cols = [c for c in base_cols if c in m.columns]
    if len(cols) < 2:
        return "Layer 2: SKIPPED — need abs_diff and gravity columns.\n"

    X = m[cols].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
    ok = y_count.notna() & X.notna().all(axis=1)
    if "origin_fips5" in m.columns:
        ok = ok & m["origin_fips5"].notna()
    y_count = y_count.loc[ok]
    X = X.loc[ok]
    groups = m.loc[ok, "origin_fips5"].astype(str)

    if len(y_count) < 10:
        return "Layer 2: SKIPPED — insufficient rows.\n"

    Xc = sm.add_constant(X, has_constant="add")

    # GEE: messy when clusters are small; still useful to try
    try:
        gee = GEE(
            y_count,
            Xc,
            groups=groups,
            family=Poisson(),
            cov_struct=Independence(),
        )
        gee_res = gee.fit()
        lines.append("=== Layer 2 — GEE Poisson (groups = origin county, independence working corr) ===\n")
        lines.append(gee_res.summary().as_text() + "\n")
    except Exception as e:
        lines.append(f"=== GEE Poisson failed: {e} ===\n")

    # Plain GLM + cluster-robust as a backup
    try:
        glm_p = sm.GLM(y_count, Xc, family=Poisson())
        gp_iid = glm_p.fit()
        lines.append("=== Layer 2 — GLM Poisson (IID SE) ===\n")
        lines.append(gp_iid.summary().as_text() + "\n")
        try:
            gp_clu = glm_p.fit(cov_type="cluster", cov_kwds={"groups": groups})
            lines.append("=== GLM Poisson — cluster-robust SE by origin ===\n")
            lines.append(gp_clu.summary().as_text() + "\n")
        except Exception as e2:
            lines.append(f"(GLM Poisson cluster SE failed: {e2})\n")
    except Exception as e:
        lines.append(f"=== GLM Poisson failed: {e} ===\n")

    # NB if counts are overdispersed (often are)
    try:
        glm_nb = sm.GLM(y_count, Xc, family=NegativeBinomial(alpha=1.0))
        nb = glm_nb.fit()
        lines.append("=== Layer 2 — GLM Negative Binomial (alpha=1.0) ===\n")
        lines.append(nb.summary().as_text() + "\n")
    except Exception as e:
        lines.append(f"=== GLM Negative Binomial failed: {e} ===\n")

    return "".join(lines)


def main() -> None:
    m = pd.read_csv(DYADIC, dtype={"origin_fips5": str, "dest_fips5": str})
    m = _prep(m)

    buf1 = fit_layer1_interaction(m)
    buf1_fe = fit_layer1_twoway_fe(m)
    buf2 = fit_layer2_glm(m)

    OUT_LAYER1.write_text(buf1)
    OUT_LAYER1_FE.write_text(buf1_fe)
    OUT_LAYER2.write_text(buf2)
    print(buf1)
    print(buf1_fe)
    print(buf2)
    print(f"Wrote {OUT_LAYER1}, {OUT_LAYER1_FE}, {OUT_LAYER2}")

    # old filename some docs still point at
    legacy = DATA_PROCESSED / "regression_ols_log_flow_summary.txt"
    legacy.write_text(buf1)
    print(f"Wrote {legacy}")

    # quick scatter for slides
    try:
        import matplotlib.pyplot as plt

        OUTPUTS.mkdir(parents=True, exist_ok=True)
        if "d_dem_two_party_share" in m.columns:
            plot_df = m.dropna(subset=["d_dem_two_party_share"])
            if plot_df.empty:
                print("Scatter skipped: no non-missing d_dem_two_party_share (add county election CSV).")
            else:
                fig, ax = plt.subplots(figsize=(6, 4))
                ax.scatter(plot_df["d_dem_two_party_share"], plot_df["log_flow"], alpha=0.5, s=12)
                ax.set_xlabel("Destination county Dem two-party share (2020)")
                ax.set_ylabel("log(1 + IRS returns)")
                ax.set_title("NY→FL flows vs destination Dem share (county-level)")
                fig.tight_layout()
                fig.savefig(OUTPUTS / "sorting_flow_vs_dest_dem.png", dpi=150)
                print(f"Saved {OUTPUTS / 'sorting_flow_vs_dest_dem.png'}")
                plt.close()
    except Exception as e:
        print(f"Plot skipped: {e}")


if __name__ == "__main__":
    main()
