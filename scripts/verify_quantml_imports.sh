#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/Users/zhoutaoran/Desktop/stock_platform"
QUANTML_PYTHON="${PROJECT_ROOT}/scripts/quantml-python"

"${QUANTML_PYTHON}" -c "import xgboost, lightgbm; print('xgboost ok'); print('lightgbm ok')"
