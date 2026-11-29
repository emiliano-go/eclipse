#!/bin/bash
# Two stages over one clock: prose first, then the same prose rendered as
# instruction/answer pairs, starting from the prose weights. Total minutes is
# split so the instruction stage gets enough steps to change the format it
# answers in without erasing the language the first stage paid for.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
S1_MIN=${S1_MIN:-216}
S2_MIN=${S2_MIN:-84}
BATCH=${BATCH:-4}
ACCUM=${ACCUM:-8}
TILE=${TILE:-1024}
D=${D:-256}
LR1=${LR1:-3e-4}
LR2=${LR2:-8e-5}

echo "=== stage 1 prose $(date -Is) batch=$BATCH accum=$ACCUM ==="
"$PY" -u runwide.py --minutes "$S1_MIN" --arm lean --d "$D" --layers 8 --tile "$TILE" \
  --batch "$BATCH" --accum "$ACCUM" --repeat_frac 0 --lr "$LR1" --eval_every 1000 \
  --train_dir /data/ornith-byte/plain/ts-train \
  --val_dir /data/ornith-byte/plain/val-ts \
  --out /data/ornith-byte/runs/final_ts.pt \
  --log /data/ornith-byte/runs/final_ts.jsonl

echo "=== stage 2 instruct $(date -Is) ==="
"$PY" -u runwide.py --minutes "$S2_MIN" --arm lean --d "$D" --layers 8 --tile "$TILE" \
  --batch "$BATCH" --accum "$ACCUM" --repeat_frac 0 --lr "$LR2" --warmup 100 \
  --eval_every 500 --init /data/ornith-byte/runs/final_ts.pt \
  --train_dir /data/ornith-byte/plain/tsi-train \
  --val_dir /data/ornith-byte/plain/tsi-val \
  --out /data/ornith-byte/runs/final_tsi.pt \
  --log /data/ornith-byte/runs/final_tsi.jsonl

echo "=== curriculum done $(date -Is) ==="
