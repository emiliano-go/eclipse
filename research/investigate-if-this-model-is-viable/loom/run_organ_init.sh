#!/bin/bash
# The organ question from the only angle still open: does adding organs to a
# model that already works beat training the same weights for the same clock?
# Every previous organ arm started from random init and lost partly because
# 828 steps is not enough to catch up, so the comparison confounded organ
# quality with optimiser state. Here both arms start from final_ts.pt
# (lean, 8,541,952 params, 36,424 steps, val 0.4861 over 8 windows) and the
# full arm loads it with strict=0, so the organ parameters are the only ones
# that begin untrained. Scoring is outside the loop over 128 windows.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
MIN=${MIN:-20}
INIT=/data/ornith-byte/runs/final_ts.pt

echo "=== reference: the init checkpoint, 128 windows $(date -Is) ==="
"$PY" -u eval_ckpt.py --ckpt "$INIT" --data_dir /data/ornith-byte/plain/val-ts --n 128

for ARM in full lean; do
  echo "=== arm $ARM from init, ${MIN} min $(date -Is) ==="
  "$PY" -u runwide.py --minutes "$MIN" --arm "$ARM" --open_gates 1 \
    --init "$INIT" --init_strict 0 \
    --d 256 --layers 8 --tile 1024 --batch 4 --accum 8 \
    --repeat_frac 0 --lr 1e-4 --warmup 50 --eval_every 300 --eval_n 16 \
    --train_dir /data/ornith-byte/plain/ts-train \
    --val_dir /data/ornith-byte/plain/val-ts \
    --out "/data/ornith-byte/runs/organinit_$ARM.pt" \
    --log "/data/ornith-byte/runs/organinit_$ARM.jsonl"
  echo "=== score $ARM 128 windows $(date -Is) ==="
  "$PY" -u eval_ckpt.py --ckpt "/data/ornith-byte/runs/organinit_$ARM.pt" \
    --data_dir /data/ornith-byte/plain/val-ts --n 128
done
echo "=== organ-from-init comparison done $(date -Is) ==="
