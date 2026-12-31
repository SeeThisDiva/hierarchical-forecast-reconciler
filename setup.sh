#!/usr/bin/env bash
set -euo pipefail
echo "Initializing hierarchical-forecast-reconciler environment..."
if [ ! -d ".git" ]; then git init; fi
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install polars pyarrow numpy scipy scikit-learn lightgbm statsforecast hierarchicalforecast datasetsforecast psutil pytest matplotlib streamlit pyyaml
echo "Setup complete. Activate with 'source .venv/bin/activate' and run 'make test' or 'reconciler validate'."
