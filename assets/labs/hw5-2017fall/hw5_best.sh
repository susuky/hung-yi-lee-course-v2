#!/usr/bin/env bash
set -e
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${HW5_PYTHON:-python3}"
exec "$python_bin" "$script_dir/submission_cli.py" "$1" "$2" "$3" "$4"
