#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
python "$SCRIPT_DIR/infer.py" "$1" "$2"
