#!/bin/bash
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
$PY -u bench_full.py --total 65536 --far 192 --hops 2 > near.log 2>&1
