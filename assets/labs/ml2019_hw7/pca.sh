#!/usr/bin/env bash
set -e
script_dir="$(cd "$(dirname "$0")" && pwd)"
python "$script_dir/pca_lab.py" submission "$1" "$2" "$3"
