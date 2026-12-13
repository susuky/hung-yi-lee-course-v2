#!/usr/bin/env bash
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
"${HW0_PYTHON:-python3}" "$script_dir/q2.py" "$1"
