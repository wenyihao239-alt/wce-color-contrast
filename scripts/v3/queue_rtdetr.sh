#!/usr/bin/env bash
set -u
GPU=$1; CONDS=${2:-"O S"}; SEEDS=${3:-"42"}; EPOCHS=${4:-60}
ROOT=/mnt/data2/wyh/wce
for c in $CONDS; do
  for s in $SEEDS; do
    bash "$ROOT/v3/scripts/train_rtdetr_one.sh" "$c" "$s" "$GPU" "$EPOCHS" 32
  done
done
echo "[$(date)] RTDETR QUEUE gpu=$GPU DONE"
