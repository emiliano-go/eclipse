#!/bin/bash
# Price the external byte index in the two regimes that matter, with no
# retraining: text the model trained on, and text it has never seen. Both write
# their per-position arrays so the gate rules can be fitted on one half and
# scored on the other by gate_rule.py.
set -u
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
CKPT=${CKPT:-/data/ornith-byte/runs/final_tsi.pt}
N=${N:-128}

echo "=== in distribution: stories, index from stories ==="
"$PY" -u bench_mixindex.py --ckpt "$CKPT" --n "$N" \
  --data_dir /data/ornith-byte/plain/val-ts \
  --train_txt /data/ornith-byte/text/tinystories_v2_train.txt \
  --index_mb 8 --save /tmp/mix_stories | tee /tmp/mix_stories.txt
"$PY" -u gate_rule.py --npz /tmp/mix_stories.npz | tee /tmp/gate_stories.txt

echo "=== out of distribution: wiki the model never trained on ==="
"$PY" -u bench_mixindex.py --ckpt "$CKPT" --n "$N" \
  --data_dir /data/ornith-byte/plain/wiki-val \
  --train_txt /data/ornith-byte/text/simplewiki_20231101.txt \
  --index_mb 8 --save /tmp/mix_wiki | tee /tmp/mix_wiki.txt
"$PY" -u gate_rule.py --npz /tmp/mix_wiki.npz | tee /tmp/gate_wiki.txt
echo "=== index pricing done $(date -Is) ==="
