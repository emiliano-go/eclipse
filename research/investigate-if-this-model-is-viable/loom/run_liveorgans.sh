#!/bin/bash
# Every organ measurement so far used samples of one tile, where the bank, the
# slow read vector and the zp mixture are written after the blocks run and first
# read at the next tile -- so nothing downstream ever consumed them and their
# gates carried no gradient at all (probe_gategrad.py, T=tile: three of five
# gates not in the graph). Here each sample spans two tiles, so the cross-tile
# path is exercised inside the sample, and the question is whether the organs
# that become live change the loss over the same wall clock.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
export CUDA_VISIBLE_DEVICES=0
MIN=${MIN:-10}
INIT=${INIT:-/data/ornith-byte/runs/final_ts.pt}

for ARM in full lean; do
  echo "=== arm $ARM seq 2048 from $INIT $(date -Is) ==="
  "$PY" -u runwide.py --minutes "$MIN" --arm "$ARM" --open_gates 1 \
    --init "$INIT" --init_strict 0 \
    --d 256 --layers 8 --tile 1024 --seq 2048 --batch 2 --accum 2 \
    --repeat_frac 0.3 --lr 1.5e-4 --warmup 50 --eval_every 100 --eval_n 24 \
    --train_dir /data/ornith-byte/plain/ts-train \
    --val_dir /data/ornith-byte/plain/val-ts \
    --out "/data/ornith-byte/runs/live_$ARM.pt" \
    --log "/data/ornith-byte/runs/live_$ARM.jsonl"
  echo "=== score $ARM 64 windows at seq 2048 ==="
  "$PY" -u eval_ckpt.py --ckpt "/data/ornith-byte/runs/live_$ARM.pt" \
    --data_dir /data/ornith-byte/plain/val-ts --n 64 --seq 2048
done
echo "=== live-organ comparison done $(date -Is) ==="
