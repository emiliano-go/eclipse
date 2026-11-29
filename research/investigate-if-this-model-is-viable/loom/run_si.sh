#!/bin/bash
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
$PY -u self_improve.py \
  --ckpt /data/ornith-byte/loom8_v7.pt \
  --cycles 3 --n_docs 32 \
  --dream_corpus /tmp/si_dreams_test.pt \
  --out /tmp/si_test.json > si_test.log 2>&1
echo "EXIT=$?" >> si_test.log
