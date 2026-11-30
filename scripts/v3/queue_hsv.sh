#!/usr/bin/env bash
# HSV_Aug queue: 3 seeds, node_03.
set -u
GPU=$1; SEEDS=${2:-"42 1024 2025"}; EPOCHS=${3:-100}
ROOT=/mnt/data2/wyh/wce
for s in $SEEDS; do bash "$ROOT/v3/scripts/train_hsv.sh" "$s" "$GPU" "$EPOCHS"; done
echo "[$(date)] HSV queue gpu=$GPU done"
