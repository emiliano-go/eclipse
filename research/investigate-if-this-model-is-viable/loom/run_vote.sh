#!/bin/bash
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f 'bench_capture.py' > /dev/null 2>&1; do sleep 5; done
exec /home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python -u bench_vote.py --out vote.json > vote.log 2>&1
