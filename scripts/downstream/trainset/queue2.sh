#!/usr/bin/env bash
# After queue.sh: "other" labels on the train windows (other_vlm.py: off-pitch + kit rule, Qwen asked what the person wears).
cd "$(dirname "$0")/../../.."
D=data/outputs/downstream/trainset
until grep -q "QUEUE DONE" $D/queue.log 2>/dev/null; do
  if grep -q "stalled" $D/queue.log 2>/dev/null; then echo "$(date) queue.sh stopped; skipping" >> $D/queue.log; exit 1; fi
  sleep 300
done
echo "$(date) other labels on train" >> $D/queue.log
.gsr_venv/Scripts/python scripts/downstream/trainset/other_vlm.py --split train 2>&1 | grep "kept\|candidate\|Error" >> $D/queue.log
echo "$(date) QUEUE2 DONE" >> $D/queue.log
