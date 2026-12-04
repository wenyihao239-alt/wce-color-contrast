#!/usr/bin/env bash
# Dynamic Manifold-Aug: per-epoch online sampling inside YOLOv5 __getitem__.
# usage: train_dyn.sh SEED GPU [EPOCHS] [BATCH] [WORKERS]
set -u
SEED=$1; GPU=$2
EPOCHS=${3:-100}; BATCH=${4:-64}; WORKERS=${5:-4}
ROOT=/mnt/data2/wyh/wce
PY=${PY:-$ROOT/venv/bin/python}
YOLO=$ROOT/WCE2024/Yolov5/yolov5
OUT=$ROOT/runs/wave1
NAME=ManifoldDyn_s${SEED}
LOG=$ROOT/v3_out/logs/${NAME}.log
mkdir -p "$ROOT/v3_out/logs" "$OUT" "$OUT/$NAME/labels"

if [ -f "$OUT/$NAME/weights/last.pt" ] && [ -f "$OUT/$NAME/train_done" ]; then
  echo "SKIP $NAME (done)"
  exit 0
fi

export CUDA_VISIBLE_DEVICES=$GPU
export WCE_DYNAMIC_MANIFOLD=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

cd "$YOLO" || exit 1
echo "[$(date)] START $NAME gpu=$GPU epochs=$EPOCHS dynamic=1"
"$PY" train.py \
  --img 576 --batch "$BATCH" --epochs "$EPOCHS" --patience 0 \
  --data "$ROOT/data/yaml_v2_S.yaml" \
  --weights yolov5s.pt --hyp "$ROOT/wce_experiment/data/hyps/hyp.controlled.yaml" \
  --workers "$WORKERS" --seed "$SEED" --cos-lr --save-period 10 \
  --project "$OUT" --name "$NAME" --exist-ok > "$LOG" 2>&1
rc=$?
echo "[$(date)] END $NAME rc=$rc"
lines=0
[ -f "$OUT/$NAME/results.csv" ] && lines=$(wc -l < "$OUT/$NAME/results.csv")
if [ -f "$OUT/$NAME/weights/last.pt" ] && [ "$lines" -ge $((EPOCHS + 1)) ]; then
  touch "$OUT/$NAME/train_done"
fi
exit 0
