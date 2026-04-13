#!/usr/bin/env bash
# Full pipeline. Offline: USE_SAMPLE_IRS=1 USE_SAMPLE_COVARIATES=1 ./run_all.sh
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)/src"
export MPLBACKEND=Agg

: "${USE_SAMPLE_IRS:=}"
: "${USE_SAMPLE_COVARIATES:=}"
# Layer 3: auto|lgbm|sklearn_gbr|hist_gbrt — see scripts/04_housing_gbdt_county.py --help
: "${HOUSING_BACKEND:=auto}"

echo "Starting pipeline (04 before 03 so housing predictions exist for dyadic merge)..."

python scripts/01_build_ny_fl_flows.py
python scripts/02_fetch_county_covariates.py
python scripts/04_housing_gbdt_county.py --backend "${HOUSING_BACKEND}"
python scripts/03_merge_and_dyadic.py
python scripts/05_sorting_and_regression.py
python scripts/06_partisan_flow_figures.py
python scripts/07_sensitivity_ablation.py
python scripts/09_glm_block_knockout.py
python scripts/08_export_tables.py
python scripts/snapshot_manifest.py

echo "All done. Outputs: data/processed/, outputs/figures/, outputs/tables/, data/SUBMISSION_MANIFEST.txt"
