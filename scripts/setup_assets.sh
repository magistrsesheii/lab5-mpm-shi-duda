#!/usr/bin/env bash
# Link the lab4 assets this notebook reads: the MVTec AD screw images and the two
# final checkpoints. Run from the repository root on the machine that already ran lab4.
set -euo pipefail

LAB4_DIR="${LAB4_DIR:-../lab3}"
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

if [[ ! -d "$LAB4_DIR/data/mvtec_ad/screw" ]]; then
    echo "MVTec AD screw not found under $LAB4_DIR/data/mvtec_ad/screw" >&2
    exit 1
fi
if [[ ! -f "$LAB4_DIR/checkpoints/feature_ae_best.pt" || ! -f "$LAB4_DIR/checkpoints/cae_best.pt" ]]; then
    echo "lab4 checkpoints not found under $LAB4_DIR/checkpoints" >&2
    exit 1
fi

ln -sfn "$LAB4_DIR/data" data
mkdir -p checkpoints
cp -n "$LAB4_DIR/checkpoints/feature_ae_best.pt" "$LAB4_DIR/checkpoints/cae_best.pt" checkpoints/
echo "linked data -> $LAB4_DIR/data"
echo "copied $(ls checkpoints | wc -l) checkpoints"
