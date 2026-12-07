#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_executable="${HW12_PYTHON:-python}"
"$python_executable" "$script_dir/ml2020_hw12.py" --predict \
  "$script_dir/output/ml2020-hw12/dann_lambda_0.1.pt" "$1" "$2"
