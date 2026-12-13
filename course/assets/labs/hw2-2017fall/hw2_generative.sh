#!/usr/bin/env bash
hw2_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
hw2_python="${HW2_PYTHON:-python3}"
exec "$hw2_python" "$hw2_dir/predict.py" --role generative "$@"
