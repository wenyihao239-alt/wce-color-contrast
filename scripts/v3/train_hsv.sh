#!/usr/bin/env bash
# Train one HSV_Aug control run on the S baseline images.
# usage: train_hsv.sh SEED GPU [EPOCHS]
set -u
SEED=$1; GPU=$2; EPOCHS=${3:-100}
ROOT=/mnt/data2/wyh/wce
PY=${PY:-$ROOT/venv/bin/python}
YOLO=$ROOT/WCE2024/Yolov5/yolov5
OUT=$ROOT/runs/wave1
NAME=HSV_s${SEED}
LOG=$ROOT/v3_out/logs/${NAME}.log
mkdir -p "$ROOT/v3_out/logs" "$OUT" "$OUT/$NAME/labels"
[ -f "$OUT/$NAME/train_done" ] && { echo "SKIP $NAME"; exit 0; }

export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
cd "$YOLO" || exit 1
echo "[$(date)] START $NAME gpu=$GPU"
"$PY" train.py --img 576 --batch 64 --epochs "$EPOCHS" --patience 0 \
  --data "$ROOT/data/yaml_v2_S.yaml" \
  --weights yolov5s.pt --hyp "$ROOT/v3/configs/hyp_hsv_aug.yaml" \
  --workers 4 --seed "$SEED" --cos-lr --save-period 10 \
  --project "$OUT" --name "$NAME" --exist-ok > "$LOG" 2>&1
lines=0; [ -f "$OUT/$NAME/results.csv" ] && lines=$(wc -l < "$OUT/$NAME/results.csv")
if [ -f "$OUT/$NAME/weights/last.pt" ] && [ "$lines" -ge $((EPOCHS + 1)) ]; then touch "$OUT/$NAME/train_done"; fi
echo "[$(date)] END $NAME"
