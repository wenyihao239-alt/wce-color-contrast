#!/usr/bin/env bash
set -u
ROOT=/mnt/data2/wyh/wce
LOG=$ROOT/v3_out/logs/launch_1100_65.log
mkdir -p "$ROOT/v3_out/logs"
for n in H_s3407 E_s3407 O_s3407; do
  t=0
  while [ ! -f "$ROOT/runs/wave1/$n/train_done" ] && [ $t -lt 10800 ]; do sleep 60; t=$((t+60)); done
done
# wait for manifold data (rsynced from node_03)
t=0
while [ "$(ls "$ROOT/data/v2/CalibManifold_Aug/images/train" 2>/dev/null | wc -l)" -lt 100 ] && [ $t -lt 5400 ]; do sleep 60; t=$((t+60)); done
echo "[$(date)] launching manifold seeds" >> "$LOG"
for pair in "42 0" "1024 1" "2025 2"; do
  set -- $pair
  setsid nohup bash "$ROOT/v3/scripts/train_one.sh" CalibManifold_Aug "$1" "$2" 100 >> "$LOG" 2>&1 < /dev/null &
done
wait
