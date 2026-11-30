#!/usr/bin/env bash
# Wave-1 YOLOv5s queue: fixed 100 epochs, no early stopping, 3 seeds.
# usage: queue_yolo.sh GPU "COND1 COND2" "SEED1 SEED2" [EPOCHS]
set -u
GPU=$1; CONDS=${2:-"O S L X H E"}; SEEDS=${3:-"42 1024 2025"}; EPOCHS=${4:-100}
ROOT=/mnt/data2/wyh/wce
for c in $CONDS; do
  for s in $SEEDS; do
    bash "$ROOT/v3/scripts/train_one.sh" "$c" "$s" "$GPU" "$EPOCHS"
  done
done
echo "[$(date)] QUEUE gpu=$GPU DONE"
