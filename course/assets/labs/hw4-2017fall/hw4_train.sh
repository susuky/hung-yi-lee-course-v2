#!/usr/bin/env bash
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
"${HW4_PYTHON:-python3}" "$SCRIPT_DIR/hw4_cli.py" train "$1" "$2"
