#!/usr/bin/env bash
script_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
python_exe="${HW3_PYTHON:-python}"
model="${HW3_CHECKPOINT:-$script_dir/ml2020-hw3-model/model.pt}"
if [ ! -f "$model" ]; then
  mkdir -p "$(dirname -- "$model")"
  curl -fL "${HW3_MODEL_URL:?Set HW3_MODEL_URL to the download URL of your trained checkpoint}" -o "$model"
fi
exec "$python_exe" "$script_dir/ml2020_hw3_cnn.py" test "$1" "$2" \
  --checkpoint "$model" --device "${HW3_DEVICE:-cpu}" --threads "${HW3_THREADS:-4}"
