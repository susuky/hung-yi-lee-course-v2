#!/bin/sh
set -eu
HERE="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
python "$HERE/predict.py" "$1" "$2" --checkpoint "$HERE/results/cnn-rnn-fbank/best.pt"
