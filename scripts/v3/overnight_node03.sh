#!/usr/bin/env bash
# Overnight filler queues on node_03: keep GPUs busy after the wave-1 queues,
# and start H_v2 training as soon as rendering finishes.
set -u
ROOT=/mnt/data2/wyh/wce
LOG=$ROOT/v3_out/logs/overnight_node03.log
FLAGS=$ROOT/data/flags
mkdir -p "$FLAGS" "$ROOT/v3_out/logs"

wait_flag () {
  while [ ! -f "$FLAGS/$1" ]; do sleep 60; done
}

echo "[$(date)] overnight coordinator start" >> "$LOG"

# ---------------- GPU 1: O/S queue -> S extra seeds -> H_v2
(
  while pgrep -f "queue_yolo.sh 1 O S" >/dev/null 2>&1; do sleep 60; done
  echo "[$(date)] gpu1 wave1 done" >> "$LOG"
  bash "$ROOT/v3/scripts/queue_yolo.sh" 1 "S" "777 999" 100 >> "$LOG" 2>&1
  bash "$ROOT/v3/scripts/queue_yolo.sh" 1 "X" "777 999" 100 >> "$LOG" 2>&1
  wait_flag H_v2.ready
  bash "$ROOT/v3/scripts/queue_yolo.sh" 1 "H_v2" "1024 2025" 100 >> "$LOG" 2>&1
) &

# ---------------- GPU 2: L/X queue -> S extra seeds (777) -> H_v2_nomask
(
  while pgrep -f "queue_yolo.sh 2 L X" >/dev/null 2>&1; do sleep 60; done
  echo "[$(date)] gpu2 wave1 done" >> "$LOG"
  bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "S" "777" 100 >> "$LOG" 2>&1
  bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "L" "777 999" 100 >> "$LOG" 2>&1
  wait_flag H_v2_nomask.ready
  bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "H_v2-nomask" "42 1024 2025" 100 >> "$LOG" 2>&1
) &

# ---------------- GPU 0: after H/E resume queue -> H_v2 seed 42
(
  while pgrep -f "queue_yolo.sh 0 H E" >/dev/null 2>&1; do sleep 60; done
  echo "[$(date)] gpu0 H/E done" >> "$LOG"
  wait_flag H_v2.ready
  bash "$ROOT/v3/scripts/queue_yolo.sh" 0 "H_v2" "42" 100 >> "$LOG" 2>&1
  echo "[$(date)] gpu0 H_v2 done" >> "$LOG"
) &

wait
