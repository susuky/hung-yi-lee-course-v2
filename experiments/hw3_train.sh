#!/usr/bin/env bash
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
python_exe="${HW3_PYTHON:-python}"
exec "$python_exe" "$script_dir/ml2020_hw3_cnn.py" train "$1" \
  --out "${HW3_MODEL_DIR:-$script_dir/ml2020-hw3-model}" \
  --epochs "${HW3_EPOCHS:-30}" --batch-size "${HW3_BATCH_SIZE:-128}" \
  --device "${HW3_DEVICE:-cpu}" --threads "${HW3_THREADS:-4}"
