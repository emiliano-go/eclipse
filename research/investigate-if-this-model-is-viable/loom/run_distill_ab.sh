#!/bin/bash
# Hard-byte training against the stored teacher distribution, at equal clock.
#
# runwide.py threw the 9B teacher away. It is worth money only if it beats
# plain cross-entropy on the same bytes in the same ten minutes, so both arms
# start from the same seed on the same corpus and differ in --distill alone.
# Planted repeats are off in both arms: they rewrite bytes that the stored
# targets describe, and runwide.py refuses the combination.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
MIN=${MIN:-10}
ARM=${ARM:-lean}
D=${D:-256}
LAYERS=${LAYERS:-8}

run_arm () {
  local tag="$1"; shift
  echo "=== $tag $(date -Is) ==="
  "$PY" -u runwide.py --minutes "$MIN" --eval_every 250 --seed 0 \
      --tile 1024 --batch 4 --accum 8 --repeat_frac 0 \
      --arm "$ARM" --d "$D" --layers "$LAYERS" \
      --out "/data/ornith-byte/dab_${tag}.pt" \
      --log "/data/ornith-byte/runs/dab_${tag}.jsonl" "$@" 2>&1 | tail -4
}

run_arm hard     --distill 0.0
run_arm distill  --distill 0.5
echo "=== DONE $(date -Is) ==="
