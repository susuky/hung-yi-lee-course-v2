#!/usr/bin/env bash
set -e
HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
exec "${PYTHON_BIN:-python}" "$HERE/air_quality.py" predict --model "$HERE/output/refit-linear_regression/weights.npz" --input "$HERE/data/test_X.csv" --output "linear_regression.csv" --checkpoint last
