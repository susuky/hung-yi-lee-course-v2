#!/usr/bin/env bash
set -e
hw3_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec "${HW3_PYTHON:-python}" "$hw3_dir/submission_cli.py" predict "$1" "$2"
