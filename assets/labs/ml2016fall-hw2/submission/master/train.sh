#!/usr/bin/env bash
set -e
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
"${PYTHON:-python3}" "$script_dir/spam_model.py" train "$1" "$2" --method logistic --transform log1p --steps 1500 --learning-rate 0.1 --lam 0.01
