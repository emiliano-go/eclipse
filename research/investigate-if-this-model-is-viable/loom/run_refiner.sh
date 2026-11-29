#!/bin/bash
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
while pgrep -f 'bench_sweep[.]py' >/dev/null 2>&1; do sleep 5; done
$PY -u bench_refiner.py --total 65536 --out refiner.json > refiner.log 2>&1
