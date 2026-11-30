#!/usr/bin/env bash
# Autonomous continuation after Exp1 locks H_v2:
#   1) wait for exp1_hv2.json
#   2) render H_v2 and the no-mask ablation
#   3) wait for GPU 2 (RT-DETR) to free up
#   4) train H_v2 for three seeds on GPU 2
set -u
ROOT=/mnt/data2/wyh/wce
PY=$ROOT/venv/bin/python
LOG=$ROOT/v3_out/logs/pipeline_hv2.log
cd "$ROOT/v3" || exit 1
echo "[$(date)] watcher start" >> "$LOG"

while [ ! -f "$ROOT/v3_out/exp1_hv2.json" ]; do sleep 300; done
echo "[$(date)] exp1 params found" >> "$LOG"
sleep 5

$PY scripts/render_hv2.py --params "$ROOT/v3_out/exp1_hv2.json" \
  --cond H_v2 --splits train,val,test --workers 8 >> "$LOG" 2>&1
echo "[$(date)] rendered H_v2 rc=$?" >> "$LOG"

$PY scripts/render_hv2.py --params "$ROOT/v3_out/exp1_hv2.json" \
  --cond H_v2-nomask --splits train,val,test --workers 8 --nomask >> "$LOG" 2>&1
echo "[$(date)] rendered H_v2-nomask rc=$?" >> "$LOG"

# wait for the RT-DETR queue on GPU 2 to finish
while pgrep -f "queue_rtdetr.sh 2" >/dev/null 2>&1; do sleep 300; done
echo "[$(date)] gpu2 free, starting H_v2 training" >> "$LOG"

bash "$ROOT/v3/scripts/queue_yolo.sh" 2 "H_v2" "42 1024 2025" 100 >> "$LOG" 2>&1
echo "[$(date)] H_v2 training done" >> "$LOG"
