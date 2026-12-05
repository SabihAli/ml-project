#!/usr/bin/env bash
# FULL_MATCH_PLAN.md step 5, unattended: wait for run_submission.py infer on the 330 train + val windows, then role/team labels on
# the train windows, then jersey labels on all. Log: data/outputs/downstream/trainset/queue.log
set -e
cd "$(dirname "$0")/../../.."
PY=.gsr_venv/Scripts/python
D=data/outputs/downstream/trainset
LOG=$D/queue.log
want=$($PY -c "import json;s=json.load(open('data/pseudo_gsr/split.json'));print(len(s['val']['windows'])+len(s['train']['windows']))")
last=$(ls $D/infer/*.pkl | wc -l); idle=0
while true; do
  n=$(ls $D/infer/*.pkl | wc -l)
  [ "$n" -ge "$want" ] && break
  if [ "$n" -eq "$last" ]; then idle=$((idle+5)); else idle=0; last=$n; fi
  if [ "$idle" -ge 45 ]; then echo "$(date) infer stalled at $n/$want for 45 min, stopping" >> $LOG; exit 1; fi
  echo "$(date) waiting for infer: $n/$want" >> $LOG
  sleep 300
done
echo "$(date) infer done; labelling train" >> $LOG
$PY scripts/downstream/trainset/label_windows.py --split train --render 1 --procs 6 2>&1 | grep -v "Warning" >> $LOG
echo "$(date) role labels done; jersey labels on val + train" >> $LOG
$PY scripts/downstream/trainset/jersey_windows.py --split all 2>&1 | grep -v "deprecated\|Warning" >> $LOG
echo "$(date) QUEUE DONE" >> $LOG
