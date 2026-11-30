#!/usr/bin/env bash
# Watchdog (node_03): fill node_65 GPUs.  GPU1/2 immediately (5 min), GPU0 only
# after 30 min of idleness (it belongs to another user).
set -u
ROOT=/mnt/data2/wyh/wce
H=192.168.10.65
LOG=$ROOT/v3_out/logs/watchdog65.log
mkdir -p "$ROOT/v3_out/logs"

ssh65 () { ssh -o BatchMode=yes -o ConnectTimeout=8 "$H" "$@"; }

job_done () {
  local t=$1 c=$2 s=$3
  if [ "$t" = "yolo" ]; then
    ssh65 "test -f $ROOT/runs/wave1/${c}_s${s}/train_done"
  else
    ssh65 "test -f $ROOT/runs/wave1_rtdetr/${c}_s${s}/train_done"
  fi
}

job_running () {
  local c=$1 s=$2
  ssh65 "pgrep -f 'name ${c}_s${s}' >/dev/null"
}

ensure_data () {
  local c=$1
  local n
  n=$(ssh65 "ls $ROOT/data/v2/$c/images/train 2>/dev/null | wc -l")
  case "$n" in ''|*[!0-9]*) n=0;; esac
  if [ "$n" -ge 100 ]; then return 0; fi
  echo "[$(date)] sync $c to node65" >> "$LOG"
  rsync -a "$ROOT/data/v2/$c/" "$H:$ROOT/data/v2/$c/" >> "$LOG" 2>&1
  rsync -a "$ROOT/data/yaml_v2_${c}.yaml" "$H:$ROOT/data/" >> "$LOG" 2>&1
  n=$(ssh65 "ls $ROOT/data/v2/$c/images/train 2>/dev/null | wc -l")
  case "$n" in ''|*[!0-9]*) n=0;; esac
  [ "$n" -ge 100 ]
}

launch () {
  local t=$1 c=$2 s=$3 g=$4
  job_done "$t" "$c" "$s" && return 1
  job_running "$c" "$s" && return 1
  ensure_data "$c" || return 1
  if [ "$t" = "yolo" ]; then
    ssh65 "cd $ROOT && setsid nohup bash v3/scripts/train_one.sh $c $s $g 100 >> $LOG 2>&1 < /dev/null &"
  else
    ssh65 "cd $ROOT && setsid nohup bash -c '$ROOT/venv/bin/python v3/scripts/train_rtdetr.py --cond $c --seed $s --epochs 60 --batch 32 --workers 6 --gpu $g --no-val --amp 0 --lr 5e-5 --name ${c}_s${s} && touch $ROOT/runs/wave1_rtdetr/${c}_s${s}/train_done' >> $LOG 2>&1 < /dev/null &"
  fi
  sleep 20
  if job_running "$c" "$s"; then
    echo "[$(date)] LAUNCH $t $c s$s on node65 GPU$g" >> "$LOG"
    return 0
  fi
  echo "[$(date)] FAILED to start $t $c s$s on GPU$g" >> "$LOG"
  return 1
}

JOBS=(
  "yolo:H_v2_active:42" "yolo:H_v2_active:1024" "yolo:H_v2_active:2025"
  "rt:H_v2_active:42" "rt:H_v2_active:2025"
  "yolo:H_v2_active-nomask:42" "yolo:H_v2_active-nomask:1024" "yolo:H_v2_active-nomask:2025"
  "rt:L:42" "rt:L:2025" "rt:E:42" "rt:S:2025" "rt:O:1024"
  "yolo:H:777" "yolo:E:777" "yolo:S:3407"
)
declare -A idle
idle[0]=0; idle[1]=0; idle[2]=0
echo "[$(date)] watchdog v3 start" >> "$LOG"
echo $$ > "$ROOT/v3_out/watchdog65.pid"
while true; do
  for g in 0 1 2; do
    used=$(ssh65 "nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits" 2>/dev/null | tr -d ' \r')
    case "$used" in ''|*[!0-9]*) used=99999;; esac
    if [ "$used" -lt 500 ]; then idle[$g]=$(( ${idle[$g]} + 5 )); else idle[$g]=0; fi
    thresh=5; [ "$g" = "0" ] && thresh=30
    if [ "${idle[$g]}" -ge "$thresh" ]; then
      for job in "${JOBS[@]}"; do
        IFS=: read -r t c s <<< "$job"
        if launch "$t" "$c" "$s" "$g"; then idle[$g]=0; break; fi
      done
    fi
  done
  sleep 300
done
