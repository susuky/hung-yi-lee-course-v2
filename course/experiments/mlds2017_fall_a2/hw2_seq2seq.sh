#!/usr/bin/env bash
set -e
CAPTION_SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
python "$CAPTION_SCRIPT_DIR/predict.py" "$1" "$2" "$3"
