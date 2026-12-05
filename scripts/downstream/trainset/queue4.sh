#!/bin/bash
# after queue2 ("other" check, Qwen) and queue3 (jersey relabel): Qwen check on the jersey labels -> jersey_v2/
cd "$(dirname "$0")/../../.."
LOG=data/outputs/downstream/trainset/queue.log
until grep -q "QUEUE2 DONE" $LOG && grep -q "QUEUE3 DONE" $LOG; do sleep 300; done
.gsr_venv/Scripts/python scripts/downstream/trainset/jersey_vlm_windows.py --split all 2>&1 | grep -v -i "warn\|Loading weights" >> $LOG
echo "$(date) QUEUE4 DONE (jersey Qwen check)" >> $LOG
