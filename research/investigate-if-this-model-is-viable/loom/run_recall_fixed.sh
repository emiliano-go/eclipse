#!/bin/bash
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
while pgrep -f 'bench_indexvalue.py' > /dev/null || pgrep -f 'bench_capture.py' > /dev/null; do sleep 15; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
$PY -u bench_pack.py > pack_fixed.log 2>&1
