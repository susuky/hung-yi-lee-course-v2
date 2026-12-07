#!/usr/bin/env bash
set -e
python "$(dirname "$0")/generate.py" "$1" "$2" "$3"
