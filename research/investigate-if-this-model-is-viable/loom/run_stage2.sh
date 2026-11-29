#!/bin/bash
# Stage 2: instruction format on top of the prose checkpoint.
#
# The header bytes ("User: ... Assistant: ") are the prompt; the story bytes
# after them are the answer. The corpus is 95% TinyStoriesInstruct with 5% of
# the stage-1 prose replayed by bytes, which is the fraction 2403.08763 measured
# as sufficient to keep the earlier distribution from being erased. LR re-warms
# to 8e-5 and decays to a tenth of it, because 2403.08763 found that both
# re-warming and re-decaying are needed and that continuing from the previous
# stage's minimum adapts worst.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
S2_MIN=${S2_MIN:-60}
BATCH=${BATCH:-16}
ACCUM=${ACCUM:-2}

while ! grep -q '"stage": "final"' /data/ornith-byte/runs/final_ts.jsonl 2>/dev/null; do
  sleep 15
done
sleep 5

"$PY" -u runwide.py --minutes "$S2_MIN" --arm lean --d 256 --layers 8 --tile 1024 \
  --batch "$BATCH" --accum "$ACCUM" --repeat_frac 0 --lr 8e-5 --warmup 120 \
  --eval_every 500 --init /data/ornith-byte/runs/final_ts.pt \
  --train_dir /data/ornith-byte/plain/tsi-mix \
  --val_dir /data/ornith-byte/plain/tsi-val \
  --out /data/ornith-byte/runs/final_tsi.pt \
  --log /data/ornith-byte/runs/final_tsi.jsonl
echo "=== stage 2 done $(date -Is) ==="
