#!/usr/bin/env python3
# ACS pulls for NY + FL counties; stitch on gazetteer (lat/lon, land area); election if you dropped a file in raw/.

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from nyfl.census_acs import fetch_acs_counties_state, fetch_gazetteer
from nyfl.paths import DATA_PROCESSED, DATA_RAW, DATA_SAMPLE

GAZ = DATA_RAW / "2020_Gaz_counties_national.txt"
ELECTION_SAMPLE = DATA_SAMPLE / "county_election_2020_ny_fl.csv"
ACS_SAMPLE = DATA_SAMPLE / "county_acs_2022_ny_fl.csv"


def _merge_gazetteer_land_lat_lon(acs: pd.DataFrame, gaz_path: Path) -> pd.DataFrame:
    # Gazetteer gives centroids + land area; we use density as a rough "rural vs urban" handle.
    if not gaz_path.exists():
        return acs
    gaz = pd.read_csv(gaz_path, sep="\t", encoding="latin-1", dtype=str)
    if "GEOID" not in gaz.columns:
        return acs
    gaz["county_fips5"] = gaz["GEOID"].astype(str).str.zfill(5)
    gaz["lat"] = pd.to_numeric(gaz.get("INTPTLAT"), errors="coerce")
    gaz["lon"] = pd.to_numeric(gaz.get("INTPTLONG"), errors="coerce")
    if "ALAND" in gaz.columns:
        aland = pd.to_numeric(gaz["ALAND"], errors="coerce")
        # ALAND is square meters; convert to square miles
        gaz["land_sqmi"] = aland / 2.589988110336e6
    keep = ["county_fips5", "lat", "lon"] + (["land_sqmi"] if "land_sqmi" in gaz.columns else [])
    acs = acs.merge(gaz[keep].drop_duplicates("county_fips5"), on="county_fips5", how="left")
    if "land_sqmi" in acs.columns and "population" in acs.columns:
        acs["pop_density"] = acs["population"] / acs["land_sqmi"].replace(0, np.nan)
        acs["log_pop_density"] = np.log1p(acs["pop_density"].clip(lower=0))
    return acs


def main() -> None:
    use_sample = os.environ.get("USE_SAMPLE_COVARIATES", "").lower() in ("1", "true", "yes")
    if use_sample:
        df = pd.read_csv(ACS_SAMPLE, dtype={"county_fips5": str})
        df["county_fips5"] = df["county_fips5"].str.zfill(5)
        el = pd.read_csv(ELECTION_SAMPLE, dtype={"county_fips5": str})
        el["county_fips5"] = el["county_fips5"].str.zfill(5)
        out = df.merge(el[["county_fips5", "dem_two_party_share"]], on="county_fips5", how="left")
        out = _merge_gazetteer_land_lat_lon(out, GAZ)
        if "land_sqmi" not in out.columns or out["land_sqmi"].isna().all():
            out["pop_density"] = out["population"] / 500.0
            out["log_pop_density"] = np.log1p(out["pop_density"].clip(lower=0))
            print("Sample mode: no gazetteer land — using rough pop_density = population/500.")
        path = DATA_PROCESSED / "county_covariates_ny_fl.csv"
        out.to_csv(path, index=False)
        print(f"Wrote sample covariates ({len(out)} counties) to {path}")
        return

    session = __import__("requests").Session()
    parts = []
    for st in ("36", "12"):
        print(f"Fetching ACS for state {st} ...")
        parts.append(fetch_acs_counties_state(st, session=session))
    acs = pd.concat(parts, ignore_index=True)

    if not GAZ.exists():
        try:
            fetch_gazetteer(str(GAZ), session=session)
        except Exception as e:
            print(f"Gazetteer download failed: {e}. Lat/lon will be missing.")

    if GAZ.exists():
        acs = _merge_gazetteer_land_lat_lon(acs, GAZ)

    elec_path = DATA_RAW / "county_election_2020.csv"
    if elec_path.exists():
        el = pd.read_csv(elec_path, dtype={"county_fips5": str})
        el["county_fips5"] = el["county_fips5"].str.zfill(5)
        if "dem_two_party_share" not in el.columns and "d_share" in el.columns:
            el = el.rename(columns={"d_share": "dem_two_party_share"})
        acs = acs.merge(el[["county_fips5", "dem_two_party_share"]], on="county_fips5", how="left")
    else:
        print(
            f"No {elec_path} found — merge election data manually. "
            f"See data/README.md. Using sample election for NY/FL subset only."
        )
        el = pd.read_csv(ELECTION_SAMPLE, dtype={"county_fips5": str})
        el["county_fips5"] = el["county_fips5"].str.zfill(5)
        acs = acs.merge(el[["county_fips5", "dem_two_party_share"]], on="county_fips5", how="left")

    path = DATA_PROCESSED / "county_covariates_ny_fl.csv"
    acs.to_csv(path, index=False)
    print(f"Wrote {len(acs)} county rows to {path}")


if __name__ == "__main__":
    main()
