#!/usr/bin/env bash
set -e
HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
"${HW4_PYTHON:-python}" "$HERE/predict.py" "$1" "$2"
