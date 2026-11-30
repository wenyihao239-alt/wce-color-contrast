#!/usr/bin/env bash
# Launch Wave-1 queues on this host (no tmux; setsid + nohup).
# usage: launch_wave1.sh ROLE   (a = .3, b = .65)
set -u
ROLE=${1:-a}
ROOT=/mnt/data2/wyh/wce
LOGS=$ROOT/v3_out/logs
mkdir -p "$LOGS"

start () {
  local name=$1; shift
  setsid nohup bash -c "$*" > "$LOGS/queue_$name.log" 2>&1 < /dev/null &
  echo "started $name pid=$!"
}

if [ "$ROLE" = "a" ]; then
  start gpu1 "bash $ROOT/v3/scripts/queue_yolo.sh 1 'O S' '42 1024 2025' 100"
  start gpu2 "bash $ROOT/v3/scripts/queue_yolo.sh 2 'L X' '42 1024 2025' 100"
else
  start gpu0 "bash $ROOT/v3/scripts/queue_yolo.sh 0 'H' '42 1024 2025' 100"
  start gpu1 "bash $ROOT/v3/scripts/queue_yolo.sh 1 'E' '42 1024 2025' 100"
fi
sleep 2
ps -ef | grep -E "queue_yolo|train\.py" | grep -v grep
