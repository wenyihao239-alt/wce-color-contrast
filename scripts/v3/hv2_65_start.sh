#!/usr/bin/env bash
# On node_65: wait for the H_v2 copy, then train on the two free GPUs (1,2).
# Everything is killed at 08:30 by stop_at_0830.sh.
set -u
ROOT=/mnt/data2/wyh/wce
LOG=$ROOT/v3_out/logs/hv2_65.log
FLAG=$ROOT/data/flags/H_v2_copied65
mkdir -p "$ROOT/v3_out/logs"
echo "[$(date)] waiting for $FLAG" >> "$LOG"
while [ ! -f "$FLAG" ]; do sleep 60; done
echo "[$(date)] data copied, starting" >> "$LOG"

bash "$ROOT/v3/scripts/queue_yolo.sh" 1 "H_v2" "42 1024" 100 >> "$LOG" 2>&1 &
P1=$!
bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "H_v2" "2025" 100 >> "$LOG" 2>&1 &
P2=$!
wait $P2
echo "[$(date)] gpu2 H_v2 done, extra H_v1 seeds" >> "$LOG"
bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "H_v1" "777 999" 100 >> "$LOG" 2>&1 &
P3=$!
wait $P1 $P3
echo "[$(date)] all node65 jobs done" >> "$LOG"
