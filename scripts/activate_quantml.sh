#!/usr/bin/env bash

PROJECT_ROOT="/Users/zhoutaoran/Desktop/stock_platform"
VENV_ACTIVATE="${PROJECT_ROOT}/.venv/bin/activate"
OPENMP_DIR="${PROJECT_ROOT}/.venv/lib/python3.13/site-packages/sklearn/.dylibs"

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  echo "Please source this script instead of executing it:" >&2
  echo "  source ${PROJECT_ROOT}/scripts/activate_quantml.sh" >&2
  exit 1
fi

if [ ! -f "${VENV_ACTIVATE}" ]; then
  echo "Missing venv activate script: ${VENV_ACTIVATE}" >&2
  return 1
fi

if [ ! -d "${OPENMP_DIR}" ]; then
  echo "Missing OpenMP runtime directory: ${OPENMP_DIR}" >&2
  return 1
fi

if [ -n "${DYLD_LIBRARY_PATH:-}" ]; then
  export DYLD_LIBRARY_PATH="${OPENMP_DIR}:${DYLD_LIBRARY_PATH}"
else
  export DYLD_LIBRARY_PATH="${OPENMP_DIR}"
fi

source "${VENV_ACTIVATE}"
echo "quantml shell activated with Python: $(python -c 'import sys; print(sys.executable)')"
