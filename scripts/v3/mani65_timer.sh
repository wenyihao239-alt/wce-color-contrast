#!/usr/bin/env bash
set -u
ROOT=/mnt/data2/wyh/wce
LOG=$ROOT/v3_out/logs/mani65.log
mkdir -p "$ROOT/v3_out/logs"
# wait until 11:00
while [ "$(date +%H%M)" -lt 1100 ]; do sleep 60; done
# free GPU0/1 from the filler seeds
pkill -f -- "--name H_s3407" 2>/dev/null
pkill -f -- "--name E_s3407" 2>/dev/null
sleep 5
echo "[$(date)] launching manifold 42/1024" >> "$LOG"
setsid nohup bash "$ROOT/v3/scripts/train_one.sh" CalibManifold_Aug 42 0 100 >> "$LOG" 2>&1 < /dev/null &
setsid nohup bash "$ROOT/v3/scripts/train_one.sh" CalibManifold_Aug 1024 1 100 >> "$LOG" 2>&1 < /dev/null &
# wait for O filler on GPU2 then run seed 2025
t=0
while [ ! -f "$ROOT/runs/wave1/O_s3407/train_done" ] && [ $t -lt 7200 ]; do sleep 60; t=$((t+60)); done
echo "[$(date)] launching manifold 2025" >> "$LOG"
bash "$ROOT/v3/scripts/train_one.sh" CalibManifold_Aug 2025 2 100 >> "$LOG" 2>&1
echo "[$(date)] manifold done" >> "$LOG"
