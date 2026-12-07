#!/usr/bin/env bash
set -e
HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
exec "${PYTHON_BIN:-python}" "$HERE/air_quality.py" predict --model "$HERE/output/refit-kaggle_best/weights.npz" --input "$HERE/data/test_X.csv" --output "kaggle_best.csv" --checkpoint last
