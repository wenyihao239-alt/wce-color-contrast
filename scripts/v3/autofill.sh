#!/usr/bin/env bash
# Auto-fill v2: keeps GPUs busy, never launches the same job twice.
# Guards: per-job launch marker, per-GPU cooldown, 2 consecutive idle polls.
set -u
ROOT=/mnt/data2/wyh/wce
PY=$ROOT/venv/bin/python
LOG=$ROOT/v3_out/logs/autofill_${HOSTTAG}.log
MARK=$ROOT/v3_out/logs/launched
mkdir -p "$ROOT/v3_out/logs" "$MARK"

running () { pgrep -f -- "--name ${1}_s${2}" >/dev/null; }
done_y () { [ -f "$ROOT/runs/wave1/${1}_s${2}/train_done" ]; }
done_r () { [ -f "$ROOT/runs/wave1_rtdetr/${1}_s${2}/train_done" ]; }

launch () {
  local t=$1 c=$2 s=$3 g=$4
  local name="${c}_s${s}"
  [ -f "$MARK/${t}_${name}" ] && return 1
  running "$c" "$s" && return 1
  if [ "$t" = "yolo" ]; then
    done_y "$c" "$s" && return 1
    [ -d "$ROOT/data/v2/$c/images/train" ] || return 1
    setsid nohup bash "$ROOT/v3/scripts/train_one.sh" "$c" "$s" "$g" 100 >> "$LOG" 2>&1 < /dev/null &
  else
    done_r "$c" "$s" && return 1
    [ -d "$ROOT/data/v2/$c/images/train" ] || return 1
    [ -f "$ROOT/weights/rtdetr-l.pt" ] || return 1
    setsid nohup bash -c "$PY $ROOT/v3/scripts/train_rtdetr.py --cond $c --seed $s --epochs 50 --batch 32 --workers 6 --gpu $g --no-val --amp 1 --lr 1e-4 --weights $ROOT/weights/rtdetr-l.pt --name ${c}_s${s} && touch $ROOT/runs/wave1_rtdetr/${c}_s${s}/train_done" >> "$LOG" 2>&1 < /dev/null &
  fi
  touch "$MARK/${t}_${name}"
  sleep 20
  running "$c" "$s" && { echo "[$(date)] LAUNCH $t $name GPU$g" >> "$LOG"; return 0; }
  echo "[$(date)] FAILED $t $name GPU$g" >> "$LOG"; return 1
}

if [ "${HOSTTAG:-x}" = "03" ]; then
  JOBS=( "rt:O:1024" "rt:S:1024" "rt:H:1024"
         "rt:L:42" "rt:E:42" "rt:X:42"
         "rt:O:2025" "rt:S:2025" "rt:H:2025" )
else
  JOBS=( "yolo:H_v2_active:3407" "yolo:H_v2_active-nomask:3407"
         "rt:L:1024" "rt:E:1024" "rt:X:1024"
         "rt:L:2025" "rt:E:2025" "rt:X:2025" )
fi

declare -A LAST=([0]=0 [1]=0 [2]=0)
declare -A LOW=([0]=0 [1]=0 [2]=0)
START=$SECONDS

while true; do
  for g in 0 1 2; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r')
    case "$used" in ''|*[!0-9]*) used=99999;; esac
    if [ "$used" -lt 1200 ]; then LOW[$g]=$(( ${LOW[$g]} + 1 )); else LOW[$g]=0; fi
    [ "${LOW[$g]}" -ge 2 ] || continue
    # cooldown: do not stack another job onto a GPU we launched on recently
    [ $(( SECONDS - ${LAST[$g]} )) -lt 900 ] && continue
    for job in "${JOBS[@]}"; do
      IFS=: read -r t c s <<< "$job"
      if launch "$t" "$c" "$s" "$g"; then
        LAST[$g]=$SECONDS; LOW[$g]=0; break
      fi
    done
  done
  # clear stale low-counters when a job is clearly resident
  sleep 120
done
