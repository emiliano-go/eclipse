#!/bin/bash
while pgrep -f 'bench_1m[.]py' > /dev/null; do sleep 10; done
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python -u bench_hostfill.py > hostfill.log 2>&1
