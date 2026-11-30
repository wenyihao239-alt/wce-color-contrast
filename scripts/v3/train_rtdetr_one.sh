#!/usr/bin/env bash
# Train one RT-DETR run (ultralytics), no per-epoch validation (final only).
set -u
COND=$1; SEED=$2; GPU=$3; EPOCHS=${4:-60}; BATCH=${5:-32}
ROOT=/mnt/data2/wyh/wce
PY=${PY:-$ROOT/venv/bin/python}
OUT=$ROOT/runs/wave1_rtdetr
NAME=${COND}_s${SEED}
LOG=$ROOT/v3_out/logs/rtdetr_${NAME}.log
mkdir -p "$ROOT/v3_out/logs" "$OUT"
if [ -f "$OUT/$NAME/weights/last.pt" ] && [ -f "$OUT/$NAME/train_done" ]; then echo "SKIP $NAME"; exit 0; fi
export CUDA_VISIBLE_DEVICES=$GPU
export OMP_NUM_THREADS=6
cd "$ROOT/v3" || exit 1
echo "[$(date)] START rtdetr $NAME gpu=$GPU"
"$PY" scripts/train_rtdetr.py --cond "$COND" --seed "$SEED" --gpu "$GPU" \
  --epochs "$EPOCHS" --batch "$BATCH" --workers 6 --name "$NAME" --no-val > "$LOG" 2>&1
rc=$?
echo "[$(date)] END $NAME rc=$rc"
[ $rc -eq 0 ] && [ -f "$OUT/$NAME/weights/last.pt" ] && touch "$OUT/$NAME/train_done"
exit 0
