#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
python_bin="${PYTHON:-python}"
"$python_bin" "$script_dir/reptile_cli.py" train "$@"
