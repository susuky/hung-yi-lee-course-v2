#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${HW6_PYTHON:-python3}"
exec "$python_bin" "$script_dir/attack.py" "$1/images" "$2" --labels "$1/labels.csv" --model vgg16 --method ifgsm --epsilon 8 --alpha 2 --steps 4 --threads 4 --batch-size 4
