#!/bin/bash
# Third stage: 18 MB of real dialogue (oasst1 + dolly, rendered as
# "User: ...\n\nAssistant: ...") on top of the instruction stage.
#
# The point is not that this produces a good assistant. It is to measure where
# it breaks: the same format, 18 MB instead of 331 MB, natural prose instead of
# generated stories, at 8.5M byte-level parameters. The val set stays the
# instruction corpus, so the log shows both whether the answers move toward
# real dialogue and how much of the instruction behaviour it costs.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
DLG_MIN=${DLG_MIN:-15}

while ! grep -q '"stage": "final"' /data/ornith-byte/runs/final_tsi.jsonl 2>/dev/null; do
  sleep 15
done
sleep 5

"$PY" -u runwide.py --minutes "$DLG_MIN" --arm lean --d 256 --layers 8 --tile 1024 \
  --batch 16 --accum 2 --repeat_frac 0 --lr 3e-5 --warmup 60 \
  --eval_every 200 --init /data/ornith-byte/runs/final_tsi.pt \
  --train_dir /data/ornith-byte/plain/dlg-train \
  --val_dir /data/ornith-byte/plain/tsi-val \
  --out /data/ornith-byte/runs/final_dlg.pt \
  --log /data/ornith-byte/runs/final_dlg.jsonl
echo "=== dialogue stage done $(date -Is) ==="
