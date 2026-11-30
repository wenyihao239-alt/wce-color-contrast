#!/usr/bin/env bash
# node_03 coordinator v3: H_v2 training is delegated to node_65 (until 08:30);
# node_03 runs the no-mask ablation and the extra seeds.
set -u
ROOT=/mnt/data2/wyh/wce
LOG=$ROOT/v3_out/logs/overnight_node03.log
FLAGS=$ROOT/data/flags
mkdir -p "$FLAGS" "$ROOT/v3_out/logs"
wait_flag () { while [ ! -f "$FLAGS/$1" ]; do sleep 60; done; }

echo "[$(date)] overnight v3 start" >> "$LOG"

(
  while pgrep -f "queue_yolo.sh 1 O S" >/dev/null 2>&1; do sleep 60; done
  echo "[$(date)] gpu1 wave1 done" >> "$LOG"
  bash "$ROOT/v3/scripts/queue_yolo.sh" 1 "S" "777 999" 100 >> "$LOG" 2>&1
  bash "$ROOT/v3/scripts/queue_yolo.sh" 1 "X" "777 999" 100 >> "$LOG" 2>&1
  wait_flag H_v2_nomask.ready
  bash "$ROOT/v3/scripts/queue_yolo.sh" 1 "H_v2-nomask" "1024" 100 >> "$LOG" 2>&1
  echo "[$(date)] gpu1 nomask 1024 done" >> "$LOG"
) &

(
  while pgrep -f "queue_yolo.sh 2 L X" >/dev/null 2>&1; do sleep 60; done
  echo "[$(date)] gpu2 wave1 done" >> "$LOG"
  bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "S" "777" 100 >> "$LOG" 2>&1
  bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "L" "777 999" 100 >> "$LOG" 2>&1
  wait_flag H_v2_nomask.ready
  bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "H_v2-nomask" "2025" 100 >> "$LOG" 2>&1
  echo "[$(date)] gpu2 nomask 2025 done" >> "$LOG"
) &

(
  while true; do
    missing=0
    for n in H_s42 E_s42 H_s1024 H_s2025 E_s1024 E_s2025; do
      [ -f "$ROOT/runs/wave1/$n/train_done" ] || missing=1
    done
    [ "$missing" -eq 0 ] && break
    sleep 120
  done
  echo "[$(date)] gpu0 H/E done" >> "$LOG"
  wait_flag H_v2_nomask.ready
  bash "$ROOT/v3/scripts/queue_yolo.sh" 0 "H_v2-nomask" "42" 100 >> "$LOG" 2>&1
  echo "[$(date)] gpu0 nomask 42 done" >> "$LOG"
) &

wait
