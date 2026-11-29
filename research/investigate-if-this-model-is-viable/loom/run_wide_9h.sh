#!/bin/bash
# Seven hours at d=256, the compute-optimal width for the clock available
# (34.3 KB/s measured -> 1.11 GB -> 90 bytes/parameter).
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom || exit 1
mkdir -p /data/ornith-byte/runs
exec /home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python -u runwide.py \
  --d 256 --layers 8 --batch 4 --accum 8 --tile 1024 \
  --lr 3e-4 --warmup 200 --minutes 420 --eval_every 1500 \
  --repeat_frac 0.3 --seed 0 \
  --out /data/ornith-byte/loom9_d256.pt \
  --log /data/ornith-byte/runs/loom9_d256.jsonl \
  > /data/ornith-byte/runs/loom9_d256.log 2>&1
