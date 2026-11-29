#!/bin/bash
# Two arms, ten minutes each, identical flags: full with every organ gate open,
# and lean with no organs. The first is the measurement this project has never
# taken, because until now the gates were registered at zero and never opened,
# so every "full" arm paid organ arithmetic and returned none of the organ
# output. Scoring is outside the loop, over 128 windows, because the in-loop
# eight-window slice moves by +-0.05 in either direction.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
MIN=${MIN:-10}

for ARM in full lean; do
  echo "=== arm $ARM $(date -Is) ==="
  "$PY" -u runwide.py --minutes "$MIN" --arm "$ARM" --open_gates 1 \
    --d 256 --layers 8 --tile 1024 --batch 4 --accum 8 \
    --repeat_frac 0 --lr 3e-4 --eval_every 500 --eval_n 16 \
    --train_dir /data/ornith-byte/plain/ts-train \
    --val_dir /data/ornith-byte/plain/val-ts \
    --out "/data/ornith-byte/runs/organ_$ARM.pt" \
    --log "/data/ornith-byte/runs/organ_$ARM.jsonl"
  echo "=== score $ARM 128 windows ==="
  "$PY" -u eval_ckpt.py --ckpt "/data/ornith-byte/runs/organ_$ARM.pt" \
    --data_dir /data/ornith-byte/plain/val-ts --n 128
done
echo "=== organ comparison done $(date -Is) ==="
