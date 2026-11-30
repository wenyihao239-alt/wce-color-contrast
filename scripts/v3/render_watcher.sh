#!/usr/bin/env bash
# Wait for Exp1 to lock H_v2, then render H_v2 and H_v2-nomask and raise flags.
set -u
ROOT=/mnt/data2/wyh/wce
PY=$ROOT/venv/bin/python
LOG=$ROOT/v3_out/logs/render_hv2.log
FLAGS=$ROOT/data/flags
mkdir -p "$FLAGS" "$ROOT/v3_out/logs"
cd "$ROOT/v3" || exit 1

while [ ! -f "$ROOT/v3_out/exp1_hv2.json" ]; do sleep 60; done
echo "[$(date)] exp1 params found" >> "$LOG"
sleep 3

$PY scripts/render_hv2.py --params "$ROOT/v3_out/exp1_hv2.json" \
  --cond H_v2 --splits train,val,test --workers 10 >> "$LOG" 2>&1
echo "[$(date)] H_v2 render rc=$?" >> "$LOG"
touch "$FLAGS/H_v2.ready"

$PY scripts/render_hv2.py --params "$ROOT/v3_out/exp1_hv2.json" \
  --cond H_v2-nomask --splits train,val,test --workers 10 --nomask >> "$LOG" 2>&1
echo "[$(date)] H_v2-nomask render rc=$?" >> "$LOG"
touch "$FLAGS/H_v2_nomask.ready"
echo "[$(date)] rendering finished" >> "$LOG"
