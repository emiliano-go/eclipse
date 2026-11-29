#!/bin/bash
# Two widths, one clock, on the prose corpus. Throughput fell only 10% across
# every batch/accum/sequence shape in bench_stepgeo.py, so the remaining way to
# buy quality with this clock is parameters; this measures whether the wider
# model earns its slower step on held-out stories.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
MIN=${MIN:-10}

arm () {
  local tag="$1"; shift
  echo "=== $tag $(date -Is) ==="
  "$PY" -u runwide.py --minutes "$MIN" --eval_every 500 --seed 0 --tile 1024 \
    --repeat_frac 0 --lr 3e-4 --arm lean \
    --train_dir /data/ornith-byte/plain/ts-train \
    --val_dir /data/ornith-byte/plain/val-ts \
    --out "/data/ornith-byte/dab_${tag}.pt" \
    --log "/data/ornith-byte/runs/dab_${tag}.jsonl" "$@" 2>&1 | tail -3
}

arm d256 --d 256 --layers 8 --batch 16 --accum 2
arm d384 --d 384 --layers 8 --batch 8  --accum 4
echo "=== DAB DONE $(date -Is) ==="
