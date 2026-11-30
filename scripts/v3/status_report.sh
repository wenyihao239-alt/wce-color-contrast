#!/usr/bin/env bash
# Writes a compact human-readable status snapshot every 5 minutes.
ROOT=/mnt/data2/wyh/wce
OUT=$ROOT/results/STATUS.md
mkdir -p "$ROOT/results"
while true; do
{
  echo "# WCE overnight status"
  echo
  echo "Updated: $(date '+%F %T')"
  echo
  echo "## GPU (node_03)"
  echo '```'
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu,power.draw --format=csv,noheader
  echo '```'
  echo
  echo "## Training epochs (wave1)"
  echo '| run | epochs | done |'
  echo '|---|---:|---|'
  for d in "$ROOT"/runs/wave1/*/results.csv; do
    [ -f "$d" ] || continue
    n=$(basename "$(dirname "$d")")
    e=$(wc -l < "$d")
    m=""; [ -f "$(dirname "$d")/train_done" ] && m="yes"
    echo "| $n | $e | $m |"
  done
  echo
  echo "## H_v2 pipeline"
  echo "- exp1 params: $([ -f "$ROOT/v3_out/exp1_hv2.json" ] && echo yes || echo no)"
  echo "- flags: $(ls "$ROOT/data/flags" 2>/dev/null | tr '\n' ' ')"
  echo "- render log: $(tail -1 "$ROOT/v3_out/logs/render_hv2.log" 2>/dev/null)"
  echo
  echo "## Exp2"
  echo '```'
  tail -3 "$ROOT/v3_out/logs/exp2_resume.log" 2>/dev/null
  echo '```'
  echo
  echo "## Exp1"
  echo '```'
  tail -2 "$ROOT/v3_out/logs/exp1.log" 2>/dev/null
  echo '```'
  echo
  echo "## Downloads"
  ls -lh "$ROOT"/weights/*.pth "$ROOT"/weights/*.pt 2>/dev/null | awk '{print "- "$9" "$5}'
  echo "- kvasir zip: $(du -h /mnt/data2/wyh/data_ext/Kvasir_Capsule_processed.zip 2>/dev/null | cut -f1)"
  echo
  echo "## Local eval (node_win)"
  echo '```'
  tail -3 /mnt/data2/wyh/wce/v3_out/local_eval_note.txt 2>/dev/null
  echo '```'
} > "$OUT".tmp
mv "$OUT".tmp "$OUT"
sleep 300
done
