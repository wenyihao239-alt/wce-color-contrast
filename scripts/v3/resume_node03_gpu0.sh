#!/usr/bin/env bash
# Resume the .65 runs on node_03 (GPU 0), then finish the remaining seeds.
set -u
ROOT=/mnt/data2/wyh/wce
PY=$ROOT/venv/bin/python
YOLO=$ROOT/WCE2024/Yolov5/yolov5
OUT=$ROOT/runs/wave1
LOG=$ROOT/v3_out/logs/resume_node03_gpu0.log
mkdir -p "$ROOT/v3_out/logs"
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

resume () {
  local name=$1
  local ckpt=$OUT/$name/weights/last.pt
  [ -f "$OUT/$name/train_done" ] && { echo "SKIP $name done"; return; }
  [ -f "$ckpt" ] || { echo "NO CKPT $name"; return; }
  echo "[$(date)] RESUME $name"
  cd "$YOLO" || return 1
  "$PY" train.py --resume "$ckpt" >> "$LOG" 2>&1
  local rc=$?
  echo "[$(date)] RESUME END $name rc=$rc"
  [ $rc -eq 0 ] && touch "$OUT/$name/train_done"
}

resume H_s42
resume E_s42

# remaining seeds for the two conditions that were hosted on .65
bash "$ROOT/v3/scripts/queue_yolo.sh" 0 "H E" "1024 2025" 100
echo "[$(date)] node03 gpu0 H/E queue done" >> "$LOG"
