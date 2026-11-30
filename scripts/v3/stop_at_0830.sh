#!/usr/bin/env bash
# Hard stop in the 08:25-08:35 window: kill only our WCE jobs on node_65.
while true; do
  hm=$((10#$(date +%H%M)))
  if [ "$hm" -ge 825 ] && [ "$hm" -le 840 ]; then break; fi
  sleep 30
done
pkill -f "hv2_65_start.sh" 2>/dev/null
pkill -f "queue_yolo.sh 1 H_v2" 2>/dev/null
pkill -f "queue_yolo.sh 2 H_v2" 2>/dev/null
pkill -f "queue_yolo.sh 2 H_v1" 2>/dev/null
pkill -f "yaml_v2_H_v2.yaml" 2>/dev/null
echo "[$(date)] stop executed (08:30 window)" >> /mnt/data2/wyh/wce/v3_out/logs/hv2_65.log
