#!/usr/bin/env bash
# Train one YOLOv5s run under the strict expanded protocol.
# usage: train_one.sh COND SEED GPU [EPOCHS] [BATCH] [WORKERS]
set -u
COND=$1; SEED=$2; GPU=$3
EPOCHS=${4:-100}; BATCH=${5:-64}; WORKERS=${6:-4}
ROOT=/mnt/data2/wyh/wce
PY=${PY:-$ROOT/venv/bin/python}
YOLO=$ROOT/WCE2024/Yolov5/yolov5
OUT=$ROOT/runs/wave1
NAME=${COND}_s${SEED}
LOG=$ROOT/v3_out/logs/${NAME}.log
mkdir -p "$ROOT/v3_out/logs" "$OUT"
# YOLOv5's final validation may write predictions under <run>/labels
mkdir -p "$OUT/$NAME/labels"

if [ -f "$OUT/$NAME/weights/last.pt" ] && [ -f "$OUT/$NAME/train_done" ]; then
  echo "SKIP $NAME (done)"
  exit 0
fi

export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=$WORKERS
export MKL_NUM_THREADS=$WORKERS

cd "$YOLO" || exit 1
echo "[$(date)] START $NAME gpu=$GPU epochs=$EPOCHS"
"$PY" train.py \
  --img 576 --batch "$BATCH" --epochs "$EPOCHS" --patience 0 \
  --data "$ROOT/data/yaml_v2_${COND}.yaml" \
  --weights yolov5s.pt --hyp "$ROOT/wce_experiment/data/hyps/hyp.controlled.yaml" \
  --workers "$WORKERS" --seed "$SEED" --cos-lr --save-period 10 \
  --project "$OUT" --name "$NAME" --exist-ok > "$LOG" 2>&1
rc=$?
echo "[$(date)] END $NAME rc=$rc"
# YOLOv5 sometimes exits non-zero after the final label-plot step even though
# training and the final checkpoint completed; treat a full results.csv as done.
lines=0
[ -f "$OUT/$NAME/results.csv" ] && lines=$(wc -l < "$OUT/$NAME/results.csv")
if [ -f "$OUT/$NAME/weights/last.pt" ] && [ "$lines" -ge $((EPOCHS + 1)) ]; then
  touch "$OUT/$NAME/train_done"
fi
exit 0
