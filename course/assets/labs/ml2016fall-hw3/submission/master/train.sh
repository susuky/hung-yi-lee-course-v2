#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
exec "${PYTHON:-python}" "$SCRIPT_DIR/train_method.py" "$1" "$2" --method self-training
