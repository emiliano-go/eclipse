#!/bin/bash
# Equal-clock comparison of the organ sets priced by bench_arms.py, plus one
# wider lean model so the extra throughput can be spent on parameters instead
# of bytes. Same seed, same data order, same LR shape; only the arm differs.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
MIN=${MIN:-10}

run_arm () {
  local tag="$1"; shift
  echo "=== $tag $(date -Is) ==="
  "$PY" -u runwide.py --minutes "$MIN" --eval_every 250 --seed 0 \
      --tile 1024 --batch 4 --accum 8 --repeat_frac 0.3 \
      --out "/data/ornith-byte/ab_${tag}.pt" \
      --log "/data/ornith-byte/runs/ab_${tag}.jsonl" "$@" 2>&1 | tail -4
}

run_arm full      --arm full      --d 256 --layers 8
run_arm smallmoe  --arm smallmoe  --d 256 --layers 8
run_arm lean256   --arm lean      --d 256 --layers 8
run_arm lean384   --arm lean      --d 384 --layers 8
echo "=== ALL DONE $(date -Is) ==="
