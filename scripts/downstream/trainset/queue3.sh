#!/bin/bash
# after queue.sh: recompute jersey labels from the saved raw reads with the looser thresholds + copy along the track
cd "$(dirname "$0")/../../.."
LOG=data/outputs/downstream/trainset/queue.log
until grep -q "QUEUE DONE" $LOG; do sleep 300; done
.gsr_venv/Scripts/python scripts/downstream/trainset/jersey_windows.py --split all --relabel >> $LOG 2>&1
echo "$(date) QUEUE3 DONE (jersey relabel)" >> $LOG
