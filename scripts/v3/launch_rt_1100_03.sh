#!/usr/bin/env bash
set -u
ROOT=/mnt/data2/wyh/wce
PY=$ROOT/venv/bin/python
LOG=$ROOT/v3_out/logs/launch_1100_03.log
mkdir -p "$ROOT/v3_out/logs"
for n in S_s3407 L_s3407 X_s3407; do
  t=0
  while [ ! -f "$ROOT/runs/wave1/$n/train_done" ] && [ $t -lt 10800 ]; do sleep 60; t=$((t+60)); done
done
echo "[$(date)] fillers done, launching RT-DETR" >> "$LOG"
launch () {
  local c=$1 g=$2
  setsid nohup "$PY" "$ROOT/v3/scripts/train_rtdetr.py" --cond "$c" --seed 42 \
    --epochs 50 --batch 32 --workers 6 --gpu "$g" --no-val --amp 1 --lr 1e-4 \
    --weights "$ROOT/weights/rtdetr-l.pt" --name "${c}_s42" >> "$LOG" 2>&1 < /dev/null &
  echo "[$(date)] RT $c on GPU$g" >> "$LOG"
}
launch O 0
launch S 1
launch H 2
wait
