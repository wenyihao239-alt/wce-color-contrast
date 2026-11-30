#!/usr/bin/env bash
# Watchdog for node_03 (runs locally): keep GPU0/1/2 busy.
set -u
ROOT=/mnt/data2/wyh/wce
LOG=$ROOT/v3_out/logs/watchdog3.log
mkdir -p "$ROOT/v3_out/logs"

done_y () { [ -f "$ROOT/runs/wave1/${1}_s${2}/train_done" ]; }
running () { pgrep -f "name ${1}_s${2}" >/dev/null; }
data_ok () {
  local c=$1 n
  n=$(ls "$ROOT/data/v2/$c/images/train" 2>/dev/null | wc -l)
  [ "$n" -ge 100 ]
}
launch_y () {
  local c=$1 s=$2 g=$3
  done_y "$c" "$s" && return 1
  running "$c" "$s" && return 1
  data_ok "$c" || return 1
  setsid nohup bash "$ROOT/v3/scripts/train_one.sh" "$c" "$s" "$g" 100 >> "$LOG" 2>&1 < /dev/null &
  sleep 20
  running "$c" "$s" && { echo "[$(date)] LAUNCH $c s$s GPU$g" >> "$LOG"; return 0; }
  echo "[$(date)] FAILED $c s$s GPU$g" >> "$LOG"; return 1
}

JOBS=(
  "H_v2_active-nomask:42" "H_v2_active-nomask:1024" "H_v2_active-nomask:2025"
  "H_v2_active:3407" "H:3407" "E:3407" "L:3407" "X:3407" "S:3407"
)declare -A idle
idle[0]=0; idle[1]=0; idle[2]=0
echo "[$(date)] node03 watchdog start" >> "$LOG"
echo $$ > "$ROOT/v3_out/watchdog3.pid"
while true; do
  for g in 0 1 2; do
    used=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' \r')
    case "$used" in ''|*[!0-9]*) used=99999;; esac
    if [ "$used" -lt 500 ]; then idle[$g]=$(( ${idle[$g]} + 5 )); else idle[$g]=0; fi
    if [ "${idle[$g]}" -ge 5 ]; then
      for job in "${JOBS[@]}"; do
        IFS=: read -r c s <<< "$job"
        if launch_y "$c" "$s" "$g"; then idle[$g]=0; break; fi
      done
    fi
  done
  sleep 300
done
