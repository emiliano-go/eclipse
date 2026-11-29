#!/bin/bash
# Wait for the paired flatness bench so the recall runs cannot inflate its 1M mark.
while pgrep -f 'bench_flat_rep[.]py' > /dev/null; do sleep 20; done
cd /home/eclipse/Documents/GitHub/research/investigate-if-this-model-is-viable/loom
PY=/home/eclipse/Documents/GitHub/accroresolv/.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "=== stage A: 16 KB ==="
$PY -u bench_recall.py --total 16384 --distances 128,512,2048,8192 --arm both > recall_a.log 2>&1
echo "=== stage B: 1 MB ==="
$PY -u bench_recall.py --total 1048576 --distances 1024,10240,102400,524288 --arm both > recall_b.log 2>&1
echo RECALL_DONE

