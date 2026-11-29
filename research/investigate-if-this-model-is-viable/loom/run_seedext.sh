#!/bin/bash
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python -u bench_seedext.py > seedext.log 2>&1
