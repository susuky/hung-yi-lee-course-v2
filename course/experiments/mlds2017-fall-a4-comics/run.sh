#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TESTING_TEXT="$1"
"${PYTHON:-python}" "$SCRIPT_DIR/generate.py" "$TESTING_TEXT" --out "$SCRIPT_DIR/samples"
