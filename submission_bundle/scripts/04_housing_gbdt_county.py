#!/usr/bin/env python3
# Predict median home value and ACS affordability index from county features (boosting).
# LightGBM if it loads; else sklearn. Affordability = rent / income (higher = more rent pressure).
# Output merged in 03 as origin/dest housing_pred, affordability_pred, dyadic gaps.

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

from nyfl.paths import DATA_PROCESSED, OUTPUTS

COV_CSV = DATA_PROCESSED / "county_covariates_ny_fl.csv"
OUT_CSV = DATA_PROCESSED / "county_housing_gbdt_predictions.csv"


def _fit_lgbm(X: np.ndarray, y: np.ndarray, feature_cols: list[str]):
    import lightgbm as lgb

    model = lgb.LGBMRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        verbose=-1,
    )
    model.fit(X, y)
    return model, "LightGBM"


def _fit_sklearn(X: np.ndarray, y: np.ndarray, feature_cols: list[str]):
    model = GradientBoostingRegressor(random_state=42, max_depth=3, n_estimators=300)
    model.fit(X, y)
    return model, "sklearn GradientBoostingRegressor"


def _train_predict(
    d: pd.DataFrame,
    target: str,
    feature_cols: list[str],
    use_lgbm: bool,
    label_prefix: str,
) -> tuple[pd.DataFrame, object | None, str | None]:
    """Returns (d with pred + resid columns), model, backend label."""
    if target not in d.columns or len(feature_cols) < 2:
        return d, None, None
    work = d.dropna(subset=[target] + feature_cols).copy()
    if work.empty:
        return d, None, None
    X = work[feature_cols].values
    y = work[target].values
    pred_col = "housing_pred" if target == "median_home_value" else "affordability_pred"
    resid_col = "resid_home_value" if target == "median_home_value" else "resid_affordability_index"

    if len(work) < 8:
        print(f"Only {len(work)} counties for {target} — fitting on all data for demo.")
        model, backend = (_fit_lgbm(X, y, feature_cols) if use_lgbm else _fit_sklearn(X, y, feature_cols))
        pred = model.predict(X)
        mae = mean_absolute_error(y, pred)
        rmse = mean_squared_error(y, pred) ** 0.5
        print(f"  [{label_prefix}] in-sample MAE: {mae:.6f}  RMSE: {rmse:.6f}  ({backend})")
        work[pred_col] = pred
        work[resid_col] = work[target] - work[pred_col]
        out = d.merge(work[["county_fips5", pred_col, resid_col]], on="county_fips5", how="left")
        return out, model, backend

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    model, backend = (_fit_lgbm(X_train, y_train, feature_cols) if use_lgbm else _fit_sklearn(X_train, y_train, feature_cols))
    pred_test = model.predict(X_test)
    mae = mean_absolute_error(y_test, pred_test)
    rmse = mean_squared_error(y_test, pred_test) ** 0.5
    print(f"  [{label_prefix}] holdout MAE: {mae:.6f}  RMSE: {rmse:.6f}  ({backend})")
    model, backend = (_fit_lgbm(X, y, feature_cols) if use_lgbm else _fit_sklearn(X, y, feature_cols))
    work[pred_col] = model.predict(X)
    work[resid_col] = work[target] - work[pred_col]
    out = d.merge(work[["county_fips5", pred_col, resid_col]], on="county_fips5", how="left")
    return out, model, backend


def main() -> None:
    df = pd.read_csv(COV_CSV, dtype={"county_fips5": str})
    df["county_fips5"] = df["county_fips5"].str.zfill(5)

    base_features = [
        c
        for c in [
            "median_gross_rent",
            "population",
            "median_hh_income",
            "pct_nh_white",
            "pct_owner_occupied",
            "owner_to_renter_ratio",
            "log_pop_density",
        ]
        if c in df.columns
    ]
    if len(base_features) < 2:
        print("Not enough feature columns for GBDT; skipping.")
        return

    use_lgbm = False
    try:
        import lightgbm  # noqa: F401

        use_lgbm = True
    except (ImportError, OSError) as e:
        print(
            f"LightGBM unavailable ({type(e).__name__}); using sklearn GradientBoostingRegressor. "
            f"To use LightGBM on Mac, install OpenMP: brew install libomp"
        )

    d = df.copy()
    d, model_h, _ = _train_predict(d, "median_home_value", base_features, use_lgbm, "home value")
    if "housing_pred" not in d.columns and "pred_median_home_value" in d.columns:
        d["housing_pred"] = d["pred_median_home_value"]
    if "housing_pred" in d.columns:
        d["pred_median_home_value"] = d["housing_pred"]
    if "resid_home_value" not in d.columns:
        d["resid_home_value"] = np.nan

    if "affordability_index" in d.columns and d["affordability_index"].notna().sum() >= 3:
        # Exclude direct pieces of the target from features when predicting affordability
        aff_features = [c for c in base_features if c not in ("median_gross_rent", "median_hh_income")]
        if len(aff_features) < 2:
            aff_features = [c for c in base_features if c != "median_gross_rent"]
        d, model_a, _ = _train_predict(d, "affordability_index", aff_features, use_lgbm, "affordability index")
        if "affordability_pred" not in d.columns:
            d["affordability_pred"] = np.nan
            d["resid_affordability_index"] = np.nan
    else:
        print("No usable affordability_index column — skipping affordability GBDT.")
        d["affordability_pred"] = np.nan
        d["resid_affordability_index"] = np.nan

    out_cols = ["county_fips5", "median_home_value", "housing_pred", "pred_median_home_value", "resid_home_value"]
    if "affordability_index" in d.columns:
        out_cols.extend(["affordability_index", "affordability_pred", "resid_affordability_index"])
    else:
        out_cols.extend(["affordability_pred", "resid_affordability_index"])
    out_pred = d[[c for c in out_cols if c in d.columns]].copy()
    out_pred.to_csv(OUT_CSV, index=False)
    print(f"Wrote {OUT_CSV}")

    if model_h is not None and hasattr(model_h, "feature_importances_"):
        imp = pd.DataFrame({"feature": base_features, "importance": getattr(model_h, "feature_importances_", np.zeros(len(base_features)))})
        imp = imp.sort_values("importance", ascending=False)
        print("Home value model — feature importance:\n" + imp.to_string(index=False))

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt

        if model_h is not None and hasattr(model_h, "feature_importances_"):
            fig, ax = plt.subplots(figsize=(6, 4))
            imp = pd.DataFrame({"feature": base_features, "importance": model_h.feature_importances_}).sort_values("importance", ascending=True)
            ax.barh(imp["feature"], imp["importance"])
            ax.set_title("Housing model — median home value (tabular boosting)")
            fig.tight_layout()
            fig.savefig(OUTPUTS / "housing_gbdt_importance.png", dpi=150)
            print(f"Saved {OUTPUTS / 'housing_gbdt_importance.png'}")
            plt.close(fig)
    except Exception as e:
        print(f"Plot skipped: {e}")


if __name__ == "__main__":
    main()
