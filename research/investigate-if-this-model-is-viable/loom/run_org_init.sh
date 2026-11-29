#!/bin/bash
# Both arms start from weights that already work. Every previous organ
# measurement started from noise, where the organs and the base model were
# equally unformed and the loss could not say which one was the problem. Here
# the base is final_ts.pt at 0.4514 nats/byte and the only question is whether
# adding the organ stack to trained weights improves it per byte and per
# second. Same twenty minutes, same flags, so the comparison is the arm and
# nothing else.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
MIN=${MIN:-20}
INIT=${INIT:-/data/ornith-byte/runs/final_ts.pt}

for ARM in full lean; do
  echo "=== arm $ARM from $INIT $(date -Is) ==="
  "$PY" -u runwide.py --minutes "$MIN" --arm "$ARM" --open_gates 1 \
    --init "$INIT" --init_strict 0 \
    --d 256 --layers 8 --tile 1024 --batch 4 --accum 8 \
    --repeat_frac 0 --lr 1.5e-4 --warmup 50 --eval_every 500 --eval_n 16 \
    --train_dir /data/ornith-byte/plain/ts-train \
    --val_dir /data/ornith-byte/plain/val-ts \
    --out "/data/ornith-byte/runs/orginit_$ARM.pt" \
    --log "/data/ornith-byte/runs/orginit_$ARM.jsonl"
  echo "=== score $ARM 128 windows ==="
  "$PY" -u eval_ckpt.py --ckpt "/data/ornith-byte/runs/orginit_$ARM.pt" \
    --data_dir /data/ornith-byte/plain/val-ts --n 128
done
echo "=== organ-from-trained comparison done $(date -Is) ==="
