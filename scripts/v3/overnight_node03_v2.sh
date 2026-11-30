#!/usr/bin/env bash
# Overnight coordinator v2 (only node_03 + local).  Fixes the GPU-0 race by
# waiting for all six H/E runs to finish before touching H_v2.
set -u
ROOT=/mnt/data2/wyh/wce
LOG=$ROOT/v3_out/logs/overnight_node03.log
FLAGS=$ROOT/data/flags
mkdir -p "$FLAGS" "$ROOT/v3_out/logs"
wait_flag () { while [ ! -f "$FLAGS/$1" ]; do sleep 60; done; }

echo "[$(date)] overnight v2 start" >> "$LOG"

# GPU 1: O/S queue -> S extra -> X extra -> H_v2 1024/2025
(
  while pgrep -f "queue_yolo.sh 1 O S" >/dev/null 2>&1; do sleep 60; done
  echo "[$(date)] gpu1 wave1 done" >> "$LOG"
  bash "$ROOT/v3/scripts/queue_yolo.sh" 1 "S" "777 999" 100 >> "$LOG" 2>&1
  bash "$ROOT/v3/scripts/queue_yolo.sh" 1 "X" "777 999" 100 >> "$LOG" 2>&1
  wait_flag H_v2.ready
  bash "$ROOT/v3/scripts/queue_yolo.sh" 1 "H_v2" "1024 2025" 100 >> "$LOG" 2>&1
  echo "[$(date)] gpu1 H_v2 done" >> "$LOG"
) &

# GPU 2: L/X queue -> S 777 -> L extra -> H_v2_nomask
(
  while pgrep -f "queue_yolo.sh 2 L X" >/dev/null 2>&1; do sleep 60; done
  echo "[$(date)] gpu2 wave1 done" >> "$LOG"
  bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "S" "777" 100 >> "$LOG" 2>&1
  bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "L" "777 999" 100 >> "$LOG" 2>&1
  wait_flag H_v2_nomask.ready
  bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "H_v2-nomask" "42 1024 2025" 100 >> "$LOG" 2>&1
  echo "[$(date)] gpu2 H_v2_nomask done" >> "$LOG"
) &

# GPU 0: wait for all six H/E runs (resume + seeds), then H_v2 seed 42
(
  while true; do
    missing=0
    for n in H_s42 E_s42 H_s1024 H_s2025 E_s1024 E_s2025; do
      [ -f "$ROOT/runs/wave1/$n/train_done" ] || missing=1
    done
    [ "$missing" -eq 0 ] && break
    sleep 120
  done
  echo "[$(date)] gpu0 H/E all done" >> "$LOG"
  wait_flag H_v2.ready
  bash "$ROOT/v3/scripts/queue_yolo.sh" 0 "H_v2" "42" 100 >> "$LOG" 2>&1
  echo "[$(date)] gpu0 H_v2 seed42 done" >> "$LOG"
) &

wait
