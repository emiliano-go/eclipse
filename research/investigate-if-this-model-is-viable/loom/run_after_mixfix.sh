#!/bin/bash
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
$PY -u bench_indexvalue.py --out indexvalue_mixfix.json > indexvalue_mixfix.log 2>&1
$PY -u bench_capture.py > capture_mixfix.log 2>&1
$PY -u bench_pack.py > pack_mixfix.log 2>&1
echo DONE > run_after_mixfix.done
