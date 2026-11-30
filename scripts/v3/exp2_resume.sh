#!/usr/bin/env bash
# Resume the frozen-detector decoupling matrix after the unexpected stop.
# Model S: full 6 conditions; model O: the four conditions not yet measured.
set -u
ROOT=/mnt/data2/wyh/wce
PY=$ROOT/venv/bin/python
cd "$ROOT/v3" || exit 1
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=$ROOT/v3_out/logs/exp2_resume.log

$PY scripts/exp2_tta.py --models S --conds O,S,L,X,H,E \
  --tiers baseline,ttn,aqr --out "$ROOT/v3_out/exp2_tta_S.json" >> "$LOG" 2>&1
echo "[$(date)] model S done rc=$?" >> "$LOG"

$PY scripts/exp2_tta.py --models O --conds L,X,H,E \
  --tiers baseline,ttn,aqr --out "$ROOT/v3_out/exp2_tta_O_rest.json" >> "$LOG" 2>&1
echo "[$(date)] model O rest done rc=$?" >> "$LOG"
