#!/usr/bin/env bash
# Sequential dynamic-Manifold queue for one GPU.
# usage: dyn_queue.sh GPU "SEED1 SEED2 ..."
set -u
GPU=$1; SEEDS=$2
ROOT=/mnt/data2/wyh/wce
for s in $SEEDS; do
  bash "$ROOT/v3/scripts/train_dyn.sh" "$s" "$GPU" 100 64 8
done
echo "[$(date)] DYN QUEUE gpu=$GPU DONE"
