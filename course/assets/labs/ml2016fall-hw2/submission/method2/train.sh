#!/usr/bin/env bash
set -e
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
"${PYTHON:-python3}" "$script_dir/spam_model.py" train "$1" "$2" --method gnb --transform log1p --variance-floor 1
