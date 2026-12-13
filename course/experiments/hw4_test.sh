#!/usr/bin/env bash
set -e
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
"${PYTHON:-python3}" "$script_dir/ml2020_hw4_rnn.py" test "$1" "$2" --checkpoint "$script_dir/model.pt"
