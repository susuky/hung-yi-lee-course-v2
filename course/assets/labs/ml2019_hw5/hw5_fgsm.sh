#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
python "$SCRIPT_DIR/attack_lab.py" export --input "$1" --output "$2" --config "$SCRIPT_DIR/results/fgsm-config.json"
