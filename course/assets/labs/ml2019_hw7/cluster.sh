#!/usr/bin/env bash
set -e
script_dir="$(cd "$(dirname "$0")" && pwd)"
python "$script_dir/cluster_lab.py" predict --images "$1" --pairs "$2" --out "$3" --model "$script_dir/results/clustering/ae128/autoencoder.pt" --cluster "$script_dir/results/clustering/ae128/whitened-cluster-model.npz"
