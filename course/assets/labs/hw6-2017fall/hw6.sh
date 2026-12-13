#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="${HW6_MODEL_DIR:-$SCRIPT_DIR/clustering}"
python3 "$SCRIPT_DIR/cluster_pipeline.py" predict --method ae-last --model-dir "$MODEL_DIR" --images "$1" --pairs "$2" --output "$3"
