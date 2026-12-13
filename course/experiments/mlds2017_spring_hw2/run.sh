#!/usr/bin/env bash
set -e
TASK_SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python "$TASK_SCRIPT_DIR/infer.py" "$1" "$2" --output "$TASK_SCRIPT_DIR/output.json"
