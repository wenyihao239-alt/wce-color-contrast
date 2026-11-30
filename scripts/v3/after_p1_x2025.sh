#!/usr/bin/env bash
# After the X 42/1024 queue finishes, train X_s2025 (P1 completion).
set -u
ROOT=/mnt/data2/wyh/wce
LOG=$ROOT/v3_out/logs/p1_gpu2_x2025.log
while pgrep -f "queue_yolo.sh 2 X 42 1024" >/dev/null 2>&1; do sleep 60; done
echo "[$(date)] starting X_s2025" >> "$LOG"
bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "X" "2025" 100 >> "$LOG" 2>&1
echo "[$(date)] X_s2025 done" >> "$LOG"
